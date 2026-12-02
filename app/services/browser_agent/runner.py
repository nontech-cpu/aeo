import asyncio
import logging
from contextlib import nullcontext
from typing import List, Callable, Optional, Dict, Any
from app.schemas.search_schema import ModelExecutionResult, AgentChoice
from app.schemas.prompt_schema import SearchPrompt
from app.services.browser_agent.browser_context import BrowserContextManager
from app.services.browser_agent.chatgpt_driver import ChatGPTDriver
from app.services.browser_agent.gemini_driver import GeminiDriver

logger = logging.getLogger(__name__)


class _EngineContextPool:
    """
    Reuses a lightweight isolated context briefly (up to 2 queries) so Gemini keeps warmed session state
    without hitting anonymous search throttles, and rotates cleanly on stalls or failures.
    """

    def __init__(self, headless: bool, max_reuses_by_engine: Optional[Dict[str, int]] = None):
        self.headless = headless
        self.max_reuses_by_engine = max_reuses_by_engine or {"chatgpt": 1, "gemini": 2}
        self._lock = asyncio.Lock()
        self._state: Dict[str, Dict[str, Any]] = {}
        self._retired: List[Any] = []

    def _limit_for(self, engine: str) -> int:
        return self.max_reuses_by_engine.get(engine, 1)

    async def _safe_close_ctx(self, ctx):
        if ctx is None:
            return
        try:
            await asyncio.wait_for(ctx.close(), timeout=5)
        except Exception:
            pass

    async def acquire(self, engine: str, force_fresh: bool = False):
        async with self._lock:
            st = self._state.setdefault(engine, {"ctx": None, "uses": 0, "refs": 0})
            ctx = st["ctx"]
            limit = self._limit_for(engine)
            needs_rotate = force_fresh or ctx is None or st["uses"] >= limit
            if needs_rotate:
                if ctx is not None:
                    if st["refs"] == 0:
                        await self._safe_close_ctx(ctx)
                    else:
                        self._retired.append(ctx)
                ctx = await BrowserContextManager.create_isolated_context(headless=self.headless)
                st["ctx"] = ctx
                st["uses"] = 0
            st["uses"] += 1
            st["refs"] += 1
            return ctx

    async def release(self, engine: str, ctx, failed: bool = False):
        async with self._lock:
            st = self._state.get(engine)
            if not st or st["ctx"] is not ctx:
                if ctx in self._retired and not ctx.pages:
                    self._retired.remove(ctx)
                    await self._safe_close_ctx(ctx)
                return
            st["refs"] = max(0, st["refs"] - 1)
            if failed:
                st["uses"] = self._limit_for(engine)
                if st["refs"] == 0:
                    await self._safe_close_ctx(ctx)
                    st["ctx"] = None

    async def close_all(self):
        async with self._lock:
            for st in self._state.values():
                await self._safe_close_ctx(st.get("ctx"))
                st["ctx"] = None
                st["uses"] = 0
                st["refs"] = 0
            for rctx in self._retired:
                await self._safe_close_ctx(rctx)
            self._retired.clear()


class BrowserAuditRunner:
    """
    High-Speed Parallel Multi-Tab Browser Audit Runner.
    Runs ChatGPT and Gemini using pooled isolated worker contexts,
    automatically throttling to single-tab sequential execution on RAM-constrained cloud containers.
    """

    @classmethod
    async def run_browser_audit(
        cls,
        prompts: List[SearchPrompt],
        agent_choice: AgentChoice = AgentChoice.ALL,
        headless: bool = True,
        concurrency_per_engine: int = 2,
        on_progress: Optional[Callable[[int, str], None]] = None,
        on_result: Optional[Callable[[ModelExecutionResult], None]] = None,
    ) -> List[ModelExecutionResult]:
        return await BrowserContextManager.run(
            cls._run_browser_audit_internal,
            prompts,
            agent_choice,
            headless,
            concurrency_per_engine,
            on_progress,
            on_result,
        )

    @classmethod
    async def _run_single_worker(
        cls,
        engine: str,
        prompt: SearchPrompt,
        idx: int,
        total_prompts: int,
        sem: asyncio.Semaphore,
        global_sem: asyncio.Semaphore,
        ctx_pool: _EngineContextPool,
        headless: bool,
        is_cloud: bool,
        progress_cb: Callable[[str], None],
        result_cb: Optional[Callable[[ModelExecutionResult], None]],
    ) -> ModelExecutionResult:
        async with sem:
            async with global_sem:
                last_err = None
                max_attempts = 2
                driver_timeout = 52 if engine == "gemini" else 48
                wait_timeout = 68 if engine == "gemini" else 62

                for attempt in range(max_attempts):
                    ctx = None
                    page = None
                    failed = False
                    try:
                        ctx = await ctx_pool.acquire(engine, force_fresh=(attempt > 0))
                        page = await ctx.new_page()
                        label = "ChatGPT" if engine == "chatgpt" else "Gemini"
                        if attempt == 0:
                            progress_cb(f"{label} Worker -> Executing Prompt {idx}/{total_prompts}: '{prompt.prompt_text}'")
                        else:
                            progress_cb(f"{label} Worker -> Retrying Prompt {idx}/{total_prompts} (attempt {attempt + 1}/{max_attempts})...")

                        if engine == "chatgpt":
                            clean_text, clean_html, sources = await asyncio.wait_for(
                                ChatGPTDriver.execute_query_rich(page, prompt.prompt_text, fresh_chat=True, timeout_seconds=driver_timeout),
                                timeout=wait_timeout,
                            )
                        else:
                            clean_text, clean_html, sources = await asyncio.wait_for(
                                GeminiDriver.execute_query_rich(page, prompt.prompt_text, fresh_chat=True, timeout_seconds=driver_timeout),
                                timeout=wait_timeout,
                            )

                        res = ModelExecutionResult(
                            engine=engine,
                            prompt_id=prompt.id,
                            prompt_text=prompt.prompt_text,
                            response_text=clean_text,
                            response_html=clean_html,
                            cited_sources=sources,
                        )
                        progress_cb(f"{label} Worker -> Completed Prompt {idx}/{total_prompts} ({len(clean_text)} chars, {len(sources)} sources)")
                        last_err = None
                        break
                    except Exception as e:
                        failed = True
                        last_err = e
                        logger.warning(f"{engine} Prompt #{prompt.id} attempt {attempt + 1}/{max_attempts} failed: {e}")
                        err_lower = str(e).lower()
                        if "crashed" in err_lower or "closed" in err_lower or "target" in err_lower:
                            await ctx_pool.close_all()
                            await BrowserContextManager.restart_browser(headless=headless)
                            await asyncio.sleep(1.0)
                    finally:
                        if page is not None:
                            try:
                                await asyncio.wait_for(page.close(), timeout=5)
                            except Exception:
                                pass
                        if ctx is not None:
                            await ctx_pool.release(engine, ctx, failed=failed)

                if last_err is not None:
                    logger.error(f"{engine} Prompt #{prompt.id} failed after retries: {last_err}")
                    res = ModelExecutionResult(
                        engine=engine,
                        prompt_id=prompt.id,
                        prompt_text=prompt.prompt_text,
                        response_text=f"Execution failed on {engine} tab: {last_err}",
                        response_html="",
                        cited_sources=[],
                        error=str(last_err),
                    )
                    progress_cb(f"{engine.capitalize()} Worker -> Prompt {idx}/{total_prompts} error: {last_err}")

                if result_cb:
                    result_cb(res)
                return res

    @classmethod
    async def _run_browser_audit_internal(
        cls,
        prompts: List[SearchPrompt],
        agent_choice: AgentChoice = AgentChoice.ALL,
        headless: bool = True,
        concurrency_per_engine: int = 3,
        on_progress: Optional[Callable[[int, str], None]] = None,
        on_result: Optional[Callable[[ModelExecutionResult], None]] = None,
    ) -> List[ModelExecutionResult]:

        is_cloud = BrowserContextManager.is_cloud_runtime()
        lock_ctx = BrowserContextManager.get_worker_lock() if is_cloud else nullcontext()

        async with lock_ctx:
            # Free any persistent browser left open from Step 1 prompt generation to keep RAM low
            await BrowserContextManager.close_persistent_context()

            effective_per_engine = 1 if is_cloud else concurrency_per_engine
            global_cap = 1 if is_cloud else max(effective_per_engine * 2, 2)

            total_tasks = len(prompts) * (2 if agent_choice == AgentChoice.ALL else 1)
            completed_count = 0

            def _emit(msg: str, increment: bool = False):
                nonlocal completed_count
                if increment:
                    completed_count += 1
                pct = int((completed_count / max(total_tasks, 1)) * 82) + 8
                logger.info(msg)
                if on_progress:
                    on_progress(min(pct, 90), msg)

            def _on_res(res: ModelExecutionResult):
                _emit(f"Saved [{res.engine.upper()}] Prompt #{res.prompt_id} result.", increment=True)
                if on_result:
                    on_result(res)

            if is_cloud:
                _emit("Cloud container detected: running memory-safe single-tab browser execution...")

            gpt_sem = asyncio.Semaphore(effective_per_engine)
            gem_sem = asyncio.Semaphore(effective_per_engine)
            global_sem = asyncio.Semaphore(global_cap)
            ctx_pool = _EngineContextPool(headless=headless, max_reuses_by_engine={"chatgpt": 1, "gemini": 2})

            tasks = []
            total_p = len(prompts)

            if agent_choice in [AgentChoice.CHATGPT, AgentChoice.ALL]:
                _emit(f"Launching {min(effective_per_engine, total_p)} ChatGPT worker(s)...")
                for idx, p in enumerate(prompts, start=1):
                    tasks.append(
                        cls._run_single_worker("chatgpt", p, idx, total_p, gpt_sem, global_sem, ctx_pool, headless, is_cloud, _emit, _on_res)
                    )

            if agent_choice in [AgentChoice.GEMINI, AgentChoice.ALL]:
                _emit(f"Launching {min(effective_per_engine, total_p)} Gemini worker(s)...")
                for idx, p in enumerate(prompts, start=1):
                    tasks.append(
                        cls._run_single_worker("gemini", p, idx, total_p, gem_sem, global_sem, ctx_pool, headless, is_cloud, _emit, _on_res)
                    )

            try:
                results = await asyncio.gather(*tasks, return_exceptions=False)
                return list(results)
            finally:
                await ctx_pool.close_all()
                if is_cloud:
                    await BrowserContextManager.close_browser()

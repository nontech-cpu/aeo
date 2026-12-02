import asyncio
import logging
import time
from typing import Tuple, List
from playwright.async_api import BrowserContext, Page, TimeoutError
from app.services.html_sanitizer import sanitize_ai_response_html, clean_citation_url

logger = logging.getLogger(__name__)


class GeminiDriver:
    """
    High-speed Google Gemini Browser Driver.
    - Waits for Angular composer hydration and uses Send button + fallback Enter.
    - Detects transient Gemini soft errors and search hangs early so retries rotate contexts cleanly.
    - Extracts clean semantic HTML (preserving comparison tables) + normalized plain text + citations.
    """

    GEMINI_URL = "https://gemini.google.com/app"
    SOFT_ERROR_MARKERS = (
        "i encountered an error doing what you asked",
        "something went wrong",
        "couldn't process your request",
        "unable to process your request",
        "unusual traffic",
        "please try again later",
        "try again in a moment",
    )

    @classmethod
    def _is_soft_error_response(cls, text: str) -> bool:
        clean = " ".join((text or "").lower().split())
        if not clean or len(clean) > 260:
            return False
        return any(marker in clean for marker in cls.SOFT_ERROR_MARKERS)

    @classmethod
    async def get_or_create_page(cls, context: BrowserContext) -> Page:
        for page in context.pages:
            if "gemini.google.com" in page.url:
                return page
        return await context.new_page()

    @classmethod
    async def execute_query_rich(
        cls,
        page: Page,
        prompt_text: str,
        fresh_chat: bool = True,
        timeout_seconds: int = 75
    ) -> Tuple[str, str, List[str]]:
        try:
            logger.info(f"[Gemini Driver] Executing query (fresh={fresh_chat}): {prompt_text[:65]}...")

            if fresh_chat or "gemini.google.com" not in page.url:
                await page.goto(cls.GEMINI_URL, wait_until="domcontentloaded", timeout=30000)

            input_selector = 'rich-textarea div[contenteditable="true"], div[role="textbox"]'
            await page.wait_for_selector(input_selector, state="visible", timeout=20000)
            # Let Angular bootstrap composer event listeners reliably before filling
            await asyncio.sleep(1.0)
            input_box = page.locator(input_selector).first

            response_selector = 'message-content'
            model_resp_selector = 'model-response'
            prev_count = await page.locator(response_selector).count()
            prev_mr_count = await page.locator(model_resp_selector).count()

            # Element-scoped fill + Send button click (more reliable than bare Enter on hydrated Angular composer)
            await input_box.click()
            await input_box.fill(prompt_text)
            await asyncio.sleep(0.35)

            send_btn = page.locator('button[aria-label="Send message"], button.send-button').first
            if await send_btn.is_visible() and await send_btn.is_enabled():
                await send_btn.click()
            else:
                await input_box.press("Enter")

            # Verify submission started within 2.5s; if not, re-submit safely
            await asyncio.sleep(2.0)
            stop_btn_selector = 'button[aria-label*="Stop"]'
            if (
                not await page.locator(stop_btn_selector).first.is_visible()
                and await page.locator(response_selector).count() == prev_count
                and await page.locator(model_resp_selector).count() == prev_mr_count
            ):
                if await send_btn.is_visible() and await send_btn.is_enabled():
                    await send_btn.click()
                else:
                    await input_box.press("Enter")

            start_ts = time.monotonic()
            deadline = start_ts + timeout_seconds
            # Fail fast if Gemini gets stuck in "Searching the web" without producing text
            first_token_deadline = start_ts + min(28, max(20, int(timeout_seconds * 0.5)))
            poll_interval = 0.5
            last_text = ""
            stable_ticks = 0
            thinking_sel = 'model-response thinking-overlay, [data-test-id="thinking-overlay-content"]'
            actions_sel = 'model-response button[aria-label*="Copy"], model-response message-actions'

            while time.monotonic() < deadline:
                await asyncio.sleep(poll_interval)

                stop_visible = await page.locator(stop_btn_selector).first.is_visible()
                thinking_visible = await page.locator(thinking_sel).first.is_visible()
                current_count = await page.locator(response_selector).count()

                if current_count > prev_count:
                    current_txt = (await page.locator(response_selector).last.inner_text(timeout=5000)).strip()
                    if current_txt:
                        if cls._is_soft_error_response(current_txt):
                            raise RuntimeError(f"Gemini returned transient error message: {current_txt}")
                        actions_visible = await page.locator(actions_sel).first.is_visible()
                        if not stop_visible and not thinking_visible:
                            if current_txt == last_text:
                                stable_ticks += 1
                            else:
                                stable_ticks = 0
                                last_text = current_txt
                            # Finalize quickly once action toolbar appears, or after ~2.0s text stability
                            if actions_visible or stable_ticks >= 4:
                                await asyncio.sleep(0.8)
                                break
                        else:
                            stable_ticks = 0
                            last_text = current_txt
                elif time.monotonic() >= first_token_deadline and not last_text:
                    raise TimeoutError("Gemini stalled before generating text (search hang)")

            if not last_text:
                raise TimeoutError("Timed out waiting for Gemini model response")

            if cls._is_soft_error_response(last_text):
                raise RuntimeError(f"Gemini returned transient error message: {last_text}")

            # Extract clean semantic HTML & citations from model-response
            last_msg_node = page.locator(response_selector).last
            raw_html = await last_msg_node.inner_html()
            native_text = (await last_msg_node.inner_text()).strip() or last_text
            clean_html, clean_text, sources = sanitize_ai_response_html(raw_html, native_inner_text=native_text)

            if cls._is_soft_error_response(clean_text):
                raise RuntimeError(f"Gemini returned transient error message: {clean_text}")

            # Check outer model-response container for additional grounding links
            container = page.locator(model_resp_selector).last
            if await container.count() > 0:
                _, _, outer_sources = sanitize_ai_response_html(await container.inner_html())
                for s in outer_sources:
                    if s not in sources:
                        sources.append(s)
                # Inspect data-url attributes that Gemini puts on custom source cards
                try:
                    data_urls = await container.evaluate(
                        "el => Array.from(el.querySelectorAll('[data-url]')).map(n => n.getAttribute('data-url')).filter(Boolean)"
                    )
                    for raw_u in data_urls or []:
                        if isinstance(raw_u, str) and raw_u.startswith("http"):
                            cleaned_u = clean_citation_url(raw_u)
                            if cleaned_u and cleaned_u not in sources:
                                sources.append(cleaned_u)
                except Exception:
                    pass

            logger.info(f"[Gemini Driver] Captured response ({len(clean_text)} chars, {len(sources)} sources)")
            return clean_text, clean_html, sources

        except Exception as e:
            logger.error(f"[Gemini Driver] Query failed: {e}")
            raise RuntimeError(f"Gemini browser execution error: {e}")

    @classmethod
    async def execute_query(
        cls,
        page: Page,
        prompt_text: str,
        fresh_chat: bool = True,
        timeout_seconds: int = 75
    ) -> Tuple[str, List[str]]:
        clean_text, _, sources = await cls.execute_query_rich(page, prompt_text, fresh_chat, timeout_seconds)
        return clean_text, sources

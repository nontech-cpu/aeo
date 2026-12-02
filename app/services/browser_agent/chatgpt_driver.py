import asyncio
import logging
import time
from typing import Tuple, List
from playwright.async_api import BrowserContext, Page, TimeoutError
from app.services.html_sanitizer import sanitize_ai_response_html

logger = logging.getLogger(__name__)

class ChatGPTDriver:
    """
    High-speed ChatGPT Browser Driver.
    - Uses element-scoped fill/press (safe for parallel isolated contexts).
    - Zero arbitrary post-goto sleeps.
    - Extracts clean semantic HTML + normalized plain text + cited URLs via BeautifulSoup.
    """

    CHATGPT_URL = "https://chatgpt.com"
    SOFT_ERROR_MARKERS = (
        "something went wrong",
        "please try again",
        "try again later",
        "too many requests",
        "rate limit",
        "you've reached",
        "you have reached",
        "network error",
        "unusual activity",
        "error in body stream",
        "load failed",
        "log in to continue",
        "log in for advice",
        "sign up for free",
        "verify you are human",
        "continue with google",
    )

    @classmethod
    def _is_soft_error_response(cls, text: str) -> bool:
        clean = " ".join((text or "").lower().split())
        if not clean or len(clean) > 260:
            return False
        if "log in" in clean and "sign up" in clean:
            return True
        return any(marker in clean for marker in cls.SOFT_ERROR_MARKERS)

    @classmethod
    async def get_or_create_page(cls, context: BrowserContext) -> Page:
        for page in context.pages:
            if "chatgpt.com" in page.url:
                return page
        return await context.new_page()

    @classmethod
    async def _extract_assistant_text_and_html(cls, msg_node) -> Tuple[str, str]:
        """Reads assistant markdown content cleanly, excluding inline login upsell banners."""
        md_loc = msg_node.locator('[data-assistant-markdown-root], .markdown').first
        if await md_loc.count() > 0:
            raw_html = await md_loc.inner_html(timeout=5000)
            native_txt = (await md_loc.inner_text(timeout=5000)).strip()
            return native_txt, raw_html
        raw_html = await msg_node.inner_html(timeout=5000)
        _, clean_txt, _ = sanitize_ai_response_html(raw_html)
        return clean_txt, raw_html

    @classmethod
    async def execute_query_rich(
        cls,
        page: Page,
        prompt_text: str,
        fresh_chat: bool = True,
        timeout_seconds: int = 75
    ) -> Tuple[str, str, List[str]]:
        try:
            logger.info(f"[ChatGPT Driver] Executing query (fresh={fresh_chat}): {prompt_text[:65]}...")

            if fresh_chat or "chatgpt.com" not in page.url:
                await page.goto(cls.CHATGPT_URL, wait_until="domcontentloaded", timeout=20000)

            input_selector = 'textarea[name="prompt"], #mobile-composer-prompt, #prompt-textarea, div[contenteditable="true"][role="textbox"]'
            await page.wait_for_selector(input_selector, state="visible", timeout=15000)
            input_box = page.locator(input_selector).first

            assistant_sel = 'li[data-message-role="assistant"], div[data-message-author-role="assistant"]'
            prev_count = await page.locator(assistant_sel).count()

            # Element-scoped instant fill + small React state tick + submit
            await input_box.click()
            await input_box.fill(prompt_text)
            await asyncio.sleep(0.3)

            send_btn_selector = 'button[aria-label="Send message"], button[data-testid="send-button"], button[aria-label="Send prompt"]'
            send_btn = page.locator(send_btn_selector).first
            if await send_btn.is_visible() and await send_btn.is_enabled():
                await send_btn.click()
            else:
                await input_box.press("Enter")

            # Ensure submission registered within 1.5s; if not, re-submit once
            await asyncio.sleep(1.2)
            if await page.locator(assistant_sel).count() == prev_count:
                try:
                    if await send_btn.is_visible() and await send_btn.is_enabled():
                        await send_btn.click()
                    elif await input_box.is_visible():
                        await input_box.press("Enter")
                except Exception:
                    pass

            # Wait dynamically using real wall-clock deadline + fail-fast stall watchdog
            start_ts = time.monotonic()
            deadline = start_ts + timeout_seconds
            first_token_deadline = start_ts + min(26, max(18, int(timeout_seconds * 0.55)))
            poll_interval = 0.35
            last_text = ""
            stable_ticks = 0

            while time.monotonic() < deadline:
                await asyncio.sleep(poll_interval)

                current_count = await page.locator(assistant_sel).count()
                if current_count > prev_count:
                    last_node = page.locator(assistant_sel).last
                    current_txt, _ = await cls._extract_assistant_text_and_html(last_node)
                    stop_visible = await page.locator('button[data-testid="stop-button"], button[aria-label="Stop generating"], button[aria-label="Stop streaming"]').first.is_visible()

                    guest_complete = await page.locator('li[data-message-role="assistant"][data-message-complete]').count() > prev_count
                    if guest_complete and current_txt and not stop_visible:
                        last_text = current_txt
                        break

                    if not stop_visible and current_txt:
                        if current_txt == last_text:
                            stable_ticks += 1
                        else:
                            stable_ticks = 0
                            last_text = current_txt
                        if stable_ticks >= 2:
                            break
                    elif current_txt:
                        stable_ticks = 0
                        last_text = current_txt
                if not last_text and time.monotonic() >= first_token_deadline:
                    raise TimeoutError("ChatGPT stalled before generating text")

            if not last_text:
                raise TimeoutError("Timed out waiting for ChatGPT assistant response")

            if cls._is_soft_error_response(last_text):
                raise RuntimeError(f"ChatGPT returned transient error/limit message: {last_text}")

            # Extract clean semantic HTML & layout-aware normalized text from markdown root + any outer citation pills
            last_msg_node = page.locator(assistant_sel).last
            native_text, md_html = await cls._extract_assistant_text_and_html(last_msg_node)
            clean_html, clean_text, sources = sanitize_ai_response_html(md_html, native_inner_text=native_text or last_text)

            try:
                outer_html = await last_msg_node.inner_html(timeout=5000)
                _, _, outer_sources = sanitize_ai_response_html(outer_html)
                for s in outer_sources:
                    if s not in sources:
                        sources.append(s)
            except Exception:
                pass

            if cls._is_soft_error_response(clean_text):
                raise RuntimeError(f"ChatGPT returned transient error/limit message: {clean_text}")

            logger.info(f"[ChatGPT Driver] Captured response ({len(clean_text)} chars, {len(sources)} clean sources)")
            return clean_text, clean_html, sources

        except Exception as e:
            logger.error(f"[ChatGPT Driver] Query failed: {e}")
            raise RuntimeError(f"ChatGPT browser execution error: {e}")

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

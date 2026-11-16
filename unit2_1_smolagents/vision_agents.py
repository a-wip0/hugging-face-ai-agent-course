"""Unit 2.1 "Vision Agents", ported to local Ollama.

Source: https://huggingface.co/learn/agents-course/en/unit2/smolagents/vision_agents

Changes from the course page:
- gpt-4o is replaced by local qwen3-vl-16k (qwen3-vl:8b-instruct with a 16k context), since
  qwen3 can't see images.
- The two images are cached in .cache/vision_agents/, and a 429 from Wikimedia is retried:
  Wikimedia throttles scripted downloads on and off.
- The browser is driven by Playwright instead of helium + Selenium, using the installed Google
  Chrome. That Chrome is a Flatpak, so it's started with a remote-debugging port and a
  throwaway profile, and Playwright attaches over CDP.
- The agent gets a live Playwright `page` instead of helium's functions. The three browser
  tools are rewritten for Playwright, and the page's undefined `helium_instructions` (taken
  from smolagents' `vision_web_browser.py`) are translated to Playwright.
- `save_screenshot` follows smolagents' version: the course's version iterates `agent.logs`
  (gone in smolagents 1.x) and mixes up `step_log` / `step_logs`.
- The agent's code runs in the main thread (`timeout_seconds=None`), because Playwright's sync
  API fails in the worker thread that smolagents' execution timeout uses.
- The browser run allows 10 steps instead of 20, for run time on local hardware.

Status on local hardware (qwen3-vl:8b-instruct, RTX 3060 6 GB): `images` succeeded in 3 of 3
runs, each in one step (25-60 s). Each run identified The Joker and returned the costume and
makeup description. One `browser` run finished in 8 steps (about 8 minutes) but only half did
the task:
- `web_search` failed because DuckDuckGo was throttling scripted searches.
- The agent went straight to Wikipedia with `page.goto`.
- It then printed the raw HTML and spent four steps parsing it with BeautifulSoup and regex,
  rather than reading the screenshot.
- Its answer was Wikipedia's intro paragraph, with no visual description of her costume.
The course's gpt-4o answer lists the costume.
(qwen2.5vl:7b, tried first, managed `images` 1 in 3 times. In `browser` it invented functions
and never navigated, so it was replaced.)

Usage: uv run unit2_1_smolagents/vision_agents.py {images,browser}
"""

import subprocess
import sys
from http import HTTPStatus
from io import BytesIO
from pathlib import Path
from time import sleep

import requests
from ollama_model import ollama_model
from PIL import Image
from playwright.sync_api import Page, sync_playwright
from smolagents import ActionStep, CodeAgent, DuckDuckGoSearchTool, tool

MODEL_ID = "qwen3-vl-16k"  # Built from ollama-models/qwen3-vl-16k.Modelfile
IMAGE_CACHE = Path(".cache/vision_agents")
DOWNLOAD_ATTEMPTS = 4

IMAGE_URLS = [
    "https://upload.wikimedia.org/wikipedia/commons/e/e8/The_Joker_at_Wax_Museum_Plus.jpg",
    "https://upload.wikimedia.org/wikipedia/en/9/98/Joker_%28DC_Comics_character%29.jpg",
]
# The course's browser-like User-Agent.
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/114.0.0.0 Safari/537.36",  # noqa: E501
}

CHROME_FLATPAK = "com.google.Chrome"
CDP_PORT = 9222
CDP_URL = f"http://localhost:{CDP_PORT}"
# A throwaway profile, so the agent never sees your own Chrome profile. It has to live inside
# the Flatpak's data dir, which the sandbox can write to.
CHROME_PROFILE = Path.home() / ".var/app" / CHROME_FLATPAK / "data/agents-course-profile"
CHROME_START_SECONDS = 30
CHROME_STOP_SECONDS = 10
PLAYWRIGHT_TIMEOUT_MS = 10_000


def download(url: str) -> bytes:
    """Return the file at `url`, cached in IMAGE_CACHE; retry while Wikimedia rate-limits (429)."""
    cached = IMAGE_CACHE / url.rsplit("/", 1)[-1]
    if cached.exists():
        return cached.read_bytes()
    for attempt in range(DOWNLOAD_ATTEMPTS):
        response = requests.get(url, headers=HEADERS, timeout=30)
        if response.status_code != HTTPStatus.TOO_MANY_REQUESTS:
            break
        sleep(5 * (attempt + 1))
    response.raise_for_status()
    IMAGE_CACHE.mkdir(parents=True, exist_ok=True)
    cached.write_bytes(response.content)
    return response.content


def load_images() -> list[Image.Image]:
    """Load the lesson's two Joker images."""
    return [Image.open(BytesIO(download(url))).convert("RGB") for url in IMAGE_URLS]


def describe_images() -> object:
    """Pass images to the agent at the start of the run and ask who the guest is."""
    agent = CodeAgent(
        tools=[],
        model=ollama_model(MODEL_ID),
        max_steps=20,
        verbosity_level=2,
    )
    return agent.run(
        """
    Describe the costume and makeup that the comic character in these photos is wearing and return the description.
    Tell me if the guest is The Joker or Wonder Woman.
    """,  # noqa: E501
        images=load_images(),
    )


def browser_tools(page: Page) -> list:
    """Return the lesson's three browser tools for a Playwright page."""

    @tool
    def search_item_ctrl_f(text: str, nth_result: int = 1) -> str:
        """Search for text on the current page via Ctrl + F and jump to the nth occurrence.

        Args:
            text: The text to search for
            nth_result: Which occurrence to jump to (default: 1)

        """
        matches = page.get_by_text(text)
        count = matches.count()
        if nth_result > count:
            msg = f"Match n°{nth_result} not found (only {count} matches found)"
            raise LookupError(msg)
        matches.nth(nth_result - 1).scroll_into_view_if_needed()
        return f"Found {count} matches for '{text}'. Focused on element {nth_result} of {count}"

    @tool
    def go_back() -> None:
        """Goes back to previous page."""
        page.go_back()

    @tool
    def close_popups() -> str:
        """Close any visible modal or pop-up on the page. Use this to dismiss pop-up windows! This does not work on cookie consent banners."""  # noqa: E501
        page.keyboard.press("Escape")
        return "Sent Escape to the page."

    return [search_item_ctrl_f, go_back, close_popups]


def screenshot_callback(page: Page):  # noqa: ANN201 - returns a smolagents step callback
    """Return a step callback that attaches a screenshot and the URL, keeping the last two."""

    def save_screenshot(memory_step: ActionStep, agent: CodeAgent) -> None:
        page.wait_for_timeout(1000)  # Let JavaScript animations happen before the screenshot
        for previous_memory_step in agent.memory.steps:  # Remove old screenshots to save tokens
            if (
                isinstance(previous_memory_step, ActionStep)
                and previous_memory_step.step_number <= memory_step.step_number - 2
            ):
                previous_memory_step.observations_images = None
        image = Image.open(BytesIO(page.screenshot()))
        print(f"Captured a browser screenshot: {image.size} pixels")  # noqa: T201
        memory_step.observations_images = [image.copy()]  # Copy so the image outlives the buffer

        url_info = f"Current url: {page.url}"
        memory_step.observations = (
            url_info
            if memory_step.observations is None
            else memory_step.observations + "\n" + url_info
        )

    return save_screenshot


BROWSER_TASK = """
I am Alfred, the butler of Wayne Manor, responsible for verifying the identity of guests at party. A superhero has arrived at the entrance claiming to be Wonder Woman, but I need to confirm if she is who she says she is.

Please search for images of Wonder Woman and generate a detailed visual description based on those images. Additionally, navigate to Wikipedia to gather key details about her appearance. With this information, I can determine whether to grant her access to the event.
"""  # noqa: E501

BROWSER_INSTRUCTIONS = """
Use your web_search tool when you want to get web search results.
Then you can use the Playwright `page` variable (sync API) to access websites. Don't use it for web search, only for navigating websites!
`page` is already open and managed: don't import playwright and don't start a browser.
Then you can go to pages!
<code>
page.goto("https://github.com/trending")
</code>

You can directly click clickable elements by inputting the text that appears on them.
<code>
page.get_by_text("Top products").first.click()
</code>

If it's a link:
<code>
page.get_by_role("link", name="Top products").first.click()
</code>

If you try to interact with an element and it's not found, you'll get a TimeoutError after 10 seconds.
In general stop your action after each button click to see what happens on your screenshot.
Never try to login in a page.

To scroll up or down, use page.mouse.wheel with the number of pixels to scroll (negative scrolls up).
<code>
page.mouse.wheel(0, 1200) # This will scroll one viewport down
</code>

When you have pop-ups with a cross icon to close, don't try to click the close icon by finding its element or targeting an 'X' element (this most often fails).
Just use your built-in tool `close_popups` to close them:
<code>
close_popups()
</code>

You can use .count() to check for the existence of an element. For example:
<code>
if page.get_by_text("Accept cookies?").count() > 0:
    page.get_by_text("I accept").first.click()
</code>

Proceed in several steps rather than trying to solve the task in one shot.
And at the end, only when you have your answer, return your final answer.
<code>
final_answer("YOUR_ANSWER_HERE")
</code>

If pages seem stuck on loading, you might have to wait, for instance `page.wait_for_timeout(5000)`. But don't overuse this!
To list elements on page, DO NOT try code-based element searches like 'page.locator("ol > li").all()': just look at the latest screenshot you have and read it visually, or use your tool search_item_ctrl_f.
Of course, you can act on buttons like a user would do when navigating.
After each code blob you write, you will be automatically provided with an updated screenshot of the browser and the current browser url.
But beware that the screenshot will only be taken at the end of the whole action, it won't see intermediate states.
Don't close the page or the browser.
When you have modals or cookie banners on screen, you should get rid of them before you can click anything else.
"""  # noqa: E501 - smolagents' helium instructions, translated to Playwright


def start_chrome() -> subprocess.Popen:
    """Start the Flatpak Google Chrome with a remote-debugging port and wait until it listens."""
    chrome = subprocess.Popen(  # noqa: S603 - fixed command, no user input
        [  # noqa: S607 - flatpak is found on PATH
            "flatpak",
            "run",
            CHROME_FLATPAK,
            f"--remote-debugging-port={CDP_PORT}",
            f"--user-data-dir={CHROME_PROFILE}",
            "--no-first-run",
            "--no-default-browser-check",
            "--force-device-scale-factor=1",
            "--window-size=1000,1350",
            "--window-position=0,0",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for _ in range(CHROME_START_SECONDS):
        try:
            requests.get(f"{CDP_URL}/json/version", timeout=1)
        except requests.ConnectionError:
            sleep(1)
        else:
            return chrome
    chrome.terminate()
    msg = f"Chrome didn't open {CDP_URL} within {CHROME_START_SECONDS} s"
    raise TimeoutError(msg)


def browse() -> object:
    """Let the agent browse with Playwright and look at a screenshot after every step."""
    chrome = start_chrome()
    try:
        with sync_playwright() as p:
            browser = p.chromium.connect_over_cdp(CDP_URL)
            try:
                page = browser.contexts[0].pages[0]
                page.set_default_timeout(PLAYWRIGHT_TIMEOUT_MS)
                agent = CodeAgent(
                    tools=[DuckDuckGoSearchTool(), *browser_tools(page)],
                    model=ollama_model(MODEL_ID),
                    step_callbacks=[screenshot_callback(page)],
                    max_steps=10,
                    verbosity_level=2,
                    # Run the agent's code in this thread: Playwright's sync API fails when
                    # called from the worker thread that smolagents' execution timeout uses.
                    executor_kwargs={"timeout_seconds": None},
                )
                return agent.run(
                    BROWSER_TASK + BROWSER_INSTRUCTIONS,
                    additional_args={"page": page},
                )
            finally:
                # Disconnecting from CDP leaves Chrome open, so ask it to quit.
                browser.new_browser_cdp_session().send("Browser.close")
    finally:
        try:
            chrome.wait(timeout=CHROME_STOP_SECONDS)
        except subprocess.TimeoutExpired:
            chrome.terminate()


EXAMPLES = {
    "images": describe_images,
    "browser": browse,
}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in EXAMPLES:  # noqa: PLR2004
        sys.exit(f"usage: {sys.argv[0]} {{{','.join(EXAMPLES)}}}")
    print(EXAMPLES[sys.argv[1]]())  # noqa: T201

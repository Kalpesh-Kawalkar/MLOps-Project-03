from pathlib import Path
import subprocess
import sys

from fastapi import FastAPI, Form
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from pydantic import BaseModel
import uvicorn

from src.textSummarizer.pipeline.predicition_pipeline import PredictionPipeline


APP_DIR = Path(__file__).resolve().parent

app = FastAPI(title="Text Summarizer API")


class PredictionRequest(BaseModel):
    text: str


def render_page(summary: str = "", source_text: str = "", error: str = "") -> str:
    summary_block = f"""
    <section class=\"panel\">
        <h2>Summary</h2>
        <div class=\"output\">{summary}</div>
    </section>
    """ if summary else ""

    error_block = f"""
    <section class=\"panel error\">
        <h2>Error</h2>
        <div class=\"output\">{error}</div>
    </section>
    """ if error else ""

    return f"""
    <!DOCTYPE html>
    <html lang=\"en\">
    <head>
        <meta charset=\"UTF-8\" />
        <meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\" />
        <title>Text Summarizer</title>
        <style>
            :root {{
                --bg: #f5efe7;
                --panel: rgba(255, 255, 255, 0.9);
                --ink: #1f1712;
                --muted: #6b5444;
                --accent: #8f4f2a;
                --accent-2: #c77632;
                --border: rgba(92, 61, 40, 0.12);
            }}
            * {{ box-sizing: border-box; }}
            body {{
                margin: 0;
                font-family: Segoe UI, Arial, sans-serif;
                background:
                    radial-gradient(circle at top left, rgba(240, 170, 80, 0.2), transparent 30%),
                    linear-gradient(180deg, #f8f3ed 0%, var(--bg) 100%);
                color: var(--ink);
            }}
            .shell {{
                max-width: 1100px;
                margin: 0 auto;
                padding: 32px 20px 48px;
            }}
            .hero {{
                background: linear-gradient(135deg, #fff7ee, #f2dfcf);
                border: 1px solid var(--border);
                border-radius: 28px;
                padding: 28px;
                box-shadow: 0 20px 45px rgba(94, 66, 45, 0.1);
                margin-bottom: 24px;
            }}
            .hero h1 {{
                margin: 0 0 10px;
                font-size: 3rem;
                color: #8b1e12;
            }}
            .hero p {{
                margin: 0;
                max-width: 760px;
                color: var(--muted);
                font-size: 1.05rem;
                line-height: 1.6;
            }}
            .grid {{
                display: grid;
                grid-template-columns: 1.2fr 0.8fr;
                gap: 24px;
            }}
            .panel {{
                background: var(--panel);
                border: 1px solid var(--border);
                border-radius: 24px;
                padding: 22px;
                box-shadow: 0 16px 34px rgba(94, 66, 45, 0.08);
            }}
            .panel h2 {{
                margin-top: 0;
                color: var(--ink);
            }}
            .error h2 {{ color: #9b1c1c; }}
            textarea {{
                width: 100%;
                min-height: 320px;
                resize: vertical;
                padding: 16px;
                border-radius: 18px;
                border: 1px solid rgba(92, 61, 40, 0.18);
                background: #fffdf9;
                color: var(--ink);
                font-size: 1rem;
                line-height: 1.6;
                outline: none;
            }}
            textarea:focus {{
                border-color: var(--accent-2);
                box-shadow: 0 0 0 4px rgba(199, 118, 50, 0.12);
            }}
            button {{
                margin-top: 16px;
                border: none;
                border-radius: 999px;
                padding: 14px 22px;
                background: linear-gradient(135deg, var(--accent), var(--accent-2));
                color: white;
                font-size: 1rem;
                font-weight: 600;
                cursor: pointer;
            }}
            button:hover {{
                filter: brightness(0.96);
            }}
            .meta {{
                display: flex;
                gap: 12px;
                flex-wrap: wrap;
                margin-top: 18px;
            }}
            .pill {{
                padding: 8px 12px;
                border-radius: 999px;
                background: #f0dfc5;
                color: #604127;
                font-size: 0.9rem;
            }}
            .output {{
                white-space: pre-wrap;
                line-height: 1.7;
                color: var(--ink);
            }}
            .side-note {{
                color: var(--muted);
                line-height: 1.7;
            }}
            a.doc-link {{
                color: var(--accent);
                text-decoration: none;
                font-weight: 600;
            }}
            @media (max-width: 900px) {{
                .grid {{ grid-template-columns: 1fr; }}
                .hero h1 {{ font-size: 2.3rem; }}
            }}
        </style>
    </head>
    <body>
        <main class=\"shell\">
            <section class=\"hero\">
                <h1>Text Summarizer Studio</h1>
                <p>Paste a long article, dialogue, notes, or meeting transcript and generate a condensed summary using the trained Pegasus pipeline behind this project.</p>
                <div class=\"meta\">
                    <span class=\"pill\">FastAPI</span>
                    <span class=\"pill\">Hugging Face Transformers</span>
                    <span class=\"pill\">Seq2Seq Summarization</span>
                </div>
            </section>

            <section class=\"grid\">
                <section class=\"panel\">
                    <h2>Enter Text</h2>
                    <form method=\"post\" action=\"/summarize\">
                        <textarea name=\"text\" placeholder=\"Paste text to summarize...\">{source_text}</textarea>
                        <button type=\"submit\">Generate Summary</button>
                    </form>
                </section>

                <section>
                    {summary_block}
                    {error_block}
                    <section class=\"panel\">
                        <h2>Quick Actions</h2>
                        <p class=\"side-note\">Use this page for interactive summarization, or visit the API docs if you want to test the endpoints directly.</p>
                        <p><a class=\"doc-link\" href=\"/docs\">Open Swagger Docs</a></p>
                        <p><a class=\"doc-link\" href=\"/train\">Trigger Training Pipeline</a></p>
                    </section>
                </section>
            </section>
        </main>
    </body>
    </html>
    """


@app.get("/", response_class=HTMLResponse, tags=["ui"])
async def index():
    return HTMLResponse(render_page())


@app.get("/docs-redirect", tags=["utility"])
async def docs_redirect():
    return RedirectResponse(url="/docs")


@app.get("/train", tags=["training"])
async def training():
    try:
        result = subprocess.run(
            [sys.executable, str(APP_DIR / "main.py")],
            cwd=str(APP_DIR),
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            details = result.stderr or result.stdout or "Unknown training error"
            return Response(f"Training failed\n\n{details}", status_code=500)
        return Response("Training successful !!")
    except Exception as e:
        return Response(f"Error Occurred! {e}", status_code=500)


@app.post("/predict", tags=["prediction"])
async def predict_route(payload: PredictionRequest):
    try:
        obj = PredictionPipeline()
        summary = obj.predict(payload.text)
        return JSONResponse({"summary": summary})
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.post("/summarize", response_class=HTMLResponse, tags=["ui"])
async def summarize_form(text: str = Form(...)):
    try:
        obj = PredictionPipeline()
        summary = obj.predict(text)
        return HTMLResponse(render_page(summary=summary, source_text=text))
    except Exception as e:
        return HTMLResponse(render_page(source_text=text, error=str(e)), status_code=500)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080)

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, JSONResponse
from typing import Optional

from .schemas import StylizeParams, HealthResponse
from .deps import model_cache
from nst.engine.classic import stylize_classic
from nst.core.utils import read_image, pil_to_tensor, tensor_to_pil

app = FastAPI(title="NST API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
async def health():
    return {"status": "ok"}


@app.get("/styles")
async def list_styles():
    # Placeholder; to be loaded from presets
    return {"presets": []}


@app.post("/stylize")
async def stylize(
    content: UploadFile = File(...),
    style: Optional[UploadFile] = File(None),
    mode: str = Form("classic"),
    size: int = Form(512),
    steps: int = Form(200),
    content_weight: float = Form(1.0),
    style_weight: float = Form(5e2),
    tv_weight: float = Form(1e-6),
    device: str = Form("auto"),
    fp16: bool = Form(True),
    preset: Optional[str] = Form(None),
):
    if mode == "fast":
        return JSONResponse(status_code=400, content={"error": "fast mode not implemented yet"})
    if style is None:
        return JSONResponse(status_code=400, content={"error": "style image required for classic mode"})

    c_bytes = await content.read()
    s_bytes = await style.read()

    # Save to temp in-memory and process through classic engine
    tmp_c = "_tmp_content_api.png"
    tmp_s = "_tmp_style_api.png"
    open(tmp_c, "wb").write(c_bytes)
    open(tmp_s, "wb").write(s_bytes)

    img, meta = stylize_classic(
        content_path=tmp_c,
        style_path=tmp_s,
        size=size,
        steps=steps,
        content_weight=content_weight,
        style_weight=style_weight,
        tv_weight=tv_weight,
        device_preference=device,
        fp16=fp16,
    )

    buf = bytearray()
    from io import BytesIO

    bio = BytesIO()
    img.save(bio, format="PNG")
    return Response(content=bio.getvalue(), media_type="image/png")

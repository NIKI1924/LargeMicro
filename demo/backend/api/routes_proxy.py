"""Tile proxy for Tianditu - same as wqpage's start-app.js proxy."""
import os
import httpx
from fastapi import APIRouter, Query
from fastapi.responses import Response

router = APIRouter(tags=["proxy"])

# Tianditu API key - set via environment variable or replace with your own
TDT_KEY = os.environ.get("TDT_KEY", "")

_client = None
def _get_client():
    global _client
    if _client is None:
        _client = httpx.Client(timeout=10, follow_redirects=True)
    return _client


@router.get("/api/tianditu/")
async def tianditu_proxy(
    T: str = Query(...),
    x: int = Query(...),
    y: int = Query(...),
    z: int = Query(...),
    s: str = Query(default="0"),
):
    """Proxy Tianditu tiles - exact same URL format as wqpage."""
    # wqpage uses: http://t{s}.tianditu.gov.cn/DataServer?T={T}&x={x}&y={y}&l={z}&tk={key}
    url = f"http://t{s}.tianditu.gov.cn/DataServer?T={T}&x={x}&y={y}&l={z}&tk={TDT_KEY}"
    try:
        resp = _get_client().get(url)
        return Response(
            content=resp.content,
            media_type=resp.headers.get("content-type", "image/png"),
            status_code=resp.status_code,
            headers={
                "Cache-Control": "public, max-age=86400",
                "Access-Control-Allow-Origin": "*",
            },
        )
    except Exception:
        return Response(content=b"", status_code=502)

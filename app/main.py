"""FastAPI application entrypoint."""

from __future__ import annotations

import logging

from fastapi import FastAPI
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import HTMLResponse

from app.api.routes import router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

COLD_START_BANNER_SNIPPET = """
<style>
  #cold-start-banner {
    display: none;
    position: fixed;
    top: 16px;
    left: 50%;
    transform: translateX(-50%);
    z-index: 9999;
    background: #1e293b;
    color: #f8fafc;
    border: 1px solid #38bdf8;
    border-radius: 10px;
    padding: 12px 20px;
    box-shadow: 0 10px 25px rgba(0, 0, 0, 0.25);
    font-family: system-ui, -apple-system, sans-serif;
    font-size: 14px;
    line-height: 1.4;
    max-width: 560px;
    align-items: center;
    gap: 12px;
  }
  #cold-start-banner.visible {
    display: flex;
  }
  .cold-start-spinner {
    width: 18px;
    height: 18px;
    border: 3px solid rgba(56, 189, 248, 0.3);
    border-top-color: #38bdf8;
    border-radius: 50%;
    animation: cold-start-spin 0.9s linear infinite;
    flex-shrink: 0;
  }
  @keyframes cold-start-spin {
    to { transform: rotate(360deg); }
  }
</style>
<div id="cold-start-banner" role="status" aria-live="polite">
  <div class="cold-start-spinner" aria-hidden="true"></div>
  <div>
    <strong>El servidor en Render est&aacute; despertando...</strong><br>
    Por favor espera unos segundos mientras inicia (puede tardar 30&ndash;60 s en el plan gratuito).
    <span id="cold-start-elapsed"></span>
  </div>
</div>
<script>
  (function () {
    const originalFetch = window.fetch.bind(window);
    const banner = document.getElementById("cold-start-banner");
    const elapsedEl = document.getElementById("cold-start-elapsed");
    let pendingRequests = 0;
    let showTimer = null;
    let tickTimer = null;
    let startedAt = null;

    function hideBanner() {
      if (showTimer) { clearTimeout(showTimer); showTimer = null; }
      if (tickTimer) { clearInterval(tickTimer); tickTimer = null; }
      startedAt = null;
      banner.classList.remove("visible");
      elapsedEl.textContent = "";
    }

    function trackRequestStart() {
      pendingRequests += 1;
      if (pendingRequests === 1) {
        startedAt = Date.now();
        showTimer = setTimeout(function () {
          if (pendingRequests > 0) {
            banner.classList.add("visible");
            tickTimer = setInterval(function () {
              const secs = Math.floor((Date.now() - startedAt) / 1000);
              elapsedEl.textContent = " (" + secs + "s)";
            }, 500);
          }
        }, 1500);
      }
    }

    function trackRequestEnd() {
      pendingRequests = Math.max(0, pendingRequests - 1);
      if (pendingRequests === 0) {
        hideBanner();
      }
    }

    window.fetch = function (input, init) {
      const url = typeof input === "string" ? input : (input && input.url) || "";
      const isApiCall = url.includes("/optimize-portfolio") || url.includes("/health");
      if (!isApiCall) {
        return originalFetch(input, init);
      }
      trackRequestStart();
      return originalFetch(input, init).finally(trackRequestEnd);
    };
  })();
</script>
"""


def create_app() -> FastAPI:
    """Application factory for clean testing and production deployment."""
    application = FastAPI(
        title="Fintual Portfolio Optimizer API",
        description=(
            "REST service for estimating optimal portfolios from daily returns "
            "using Mean-Variance (Markowitz) optimization with Ledoit-Wolf "
            "covariance shrinkage.\n\n"
            "> **Nota (Render Free):** si el servidor estuvo inactivo, la primera "
            "petición puede tardar entre 30 y 60 segundos mientras despierta."
        ),
        version="1.0.0",
        docs_url=None,
    )

    @application.get("/docs", include_in_schema=False)
    async def custom_swagger_ui_html() -> HTMLResponse:
        swagger = get_swagger_ui_html(
            openapi_url=application.openapi_url or "/openapi.json",
            title=f"{application.title} - Swagger UI",
        )
        html = swagger.body.decode("utf-8").replace(
            "</body>", f"{COLD_START_BANNER_SNIPPET}</body>"
        )
        return HTMLResponse(content=html, status_code=200)

    @application.get("/", tags=["Info"])
    async def root() -> dict[str, str]:
        return {
            "service": "Fintual Portfolio Optimizer API",
            "docs": "/docs",
            "health": "/health",
            "endpoint": "POST /optimize-portfolio",
        }

    application.include_router(router)
    return application


app = create_app()

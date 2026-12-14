import asyncio

import httpx
from pydantic import BaseModel, ConfigDict, StrictInt


class Update(BaseModel):
    model_config = ConfigDict(extra="forbid")
    strengths: dict[str, StrictInt]
    revision: str


class UpstreamError(Exception):
    pass


class Backend:
    def __init__(self, settings, client):
        self.settings = settings
        self.client = client
        self.lock = asyncio.Lock()


    async def request(self, method, path, **kwargs):
        return await self.request_json(self.client, "llama-swap", method, path, **kwargs)

    @staticmethod
    async def request_json(client, upstream, method, path, **kwargs):
        try:
            response = await client.request(method, path, **kwargs)
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPStatusError as exc:
            try:
                body = exc.response.json()
                detail = body.get("error") or body.get("message") if isinstance(body, dict) else None
                if isinstance(detail, dict):
                    detail = detail.get("message")
            except ValueError:
                detail = None
            suffix = f" — {str(detail)[:300]}" if detail else ""
            raise UpstreamError(f"{upstream} returned HTTP {exc.response.status_code}{suffix}") from exc
        except httpx.TimeoutException as exc:
            raise UpstreamError(f"{upstream} timed out. Refresh to check the model state.") from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise UpstreamError(f"Could not read a response from {upstream}.") from exc
        if isinstance(data, dict) and (data.get("success") is False or data.get("ok") is False):
            raise UpstreamError(str(data.get("error") or "The server rejected the change.")[:300])
        return data

    async def model_status(self):
        data = await self.request("GET", "/v1/models", timeout=10)
        try:
            for model in data["data"]:
                if model["id"] == self.settings.model:
                    status = model.get("status", {}).get("value")
                    return status if status in {"loaded", "unloaded", "loading"} else "available"
        except (TypeError, KeyError, AttributeError) as exc:
            raise UpstreamError("llama-swap returned an invalid model list.") from exc
        return "missing"

"""Local single-GPU HTTP text completions using one resident target/draft pair."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock
from uuid import uuid4

from quanta_decode.generate import load_decoder
from quanta_decode.speculative.coupled import Policy


def handler_for(decoder, model_name, token_limit):
    gpu = Lock()

    class Handler(BaseHTTPRequestHandler):
        def send_json(self, code, value):
            data = json.dumps(value, allow_nan=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path != "/health":
                return self.send_json(404, {"error": "unknown path"})
            self.send_json(200, {"model": model_name, "status": "ready"})

        def do_POST(self):
            if self.path != "/v1/completions":
                return self.send_json(404, {"error": "unknown path"})
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 1024*1024:
                    raise ValueError("expected a JSON body of at most 1 MiB")
                request = json.loads(self.rfile.read(length))
                if not isinstance(request, dict) or not isinstance(request.get("prompt"), str):
                    raise ValueError("prompt must be a string")
                if request.get("model", model_name) != model_name:
                    raise ValueError("unknown model")
                allowed = {"model", "prompt", "temperature", "low_temperature", "reference_entropy", "window",
                           "reset", "beta", "max_tokens", "draft_length", "seed", "adaptive_draft", "relaxation_budget"}
                unknown = request.keys() - allowed
                if unknown:
                    raise ValueError("unknown parameters: " + ", ".join(sorted(unknown)))
                integers = {"max_tokens": min(token_limit, 64), "draft_length": min(token_limit, 4) if decoder.draft is not None else 0,
                            "seed": 0, "window": min(token_limit, 16)}
                integers.update({k: request[k] for k in integers.keys() & request.keys()})
                if any(type(v) is not int for v in integers.values()):
                    raise ValueError("max_tokens, draft_length, window and seed must be integers")
                budget = integers["max_tokens"]
                if not 1 <= budget <= token_limit or not 0 <= integers["draft_length"] <= token_limit:
                    raise ValueError("generation length exceeds the configured limit")
                if not 1 <= integers["window"] <= token_limit or type(request.get("reset", False)) is not bool:
                    raise ValueError("invalid entropy window or reset flag")
                adaptive = request.get("adaptive_draft", False)
                if type(adaptive) is not bool:
                    raise ValueError("adaptive_draft must be a boolean")
                if not -(2**63) <= integers["seed"] < 2**64:
                    raise ValueError("seed is outside the PyTorch generator range")
                policy = Policy(float(request.get("temperature", .8)), float(request.get("low_temperature", .2)),
                                float(request.get("reference_entropy", 0)), integers["window"],
                                request.get("reset", False), float(request.get("beta", 0)),
                                float(request["relaxation_budget"]) if "relaxation_budget" in request else None)
                with gpu:
                    result = decoder.generate(request["prompt"], budget, integers["draft_length"], policy, integers["seed"],
                                              adaptive_draft=adaptive)
            except (TypeError, ValueError, OverflowError) as exc:
                return self.send_json(400, {"error": str(exc)})
            except RuntimeError as exc:
                self.log_error("generation failed: %s", exc)
                return self.send_json(500, {"error": "GPU generation failed"})
            count = len(result["token_ids"])
            self.send_json(200, {"id": "cmpl-" + uuid4().hex, "object": "text_completion", "model": model_name,
                                 "choices": [{"index": 0, "text": result["completion"],
                                              "finish_reason": result["finish_reason"]}],
                                 **({"relaxation_spent": result["relaxation_spent"]} if policy.relaxation_budget is not None else {}),
                                 "usage": {"prompt_tokens": result["prompt_tokens"], "completion_tokens": count,
                                           "total_tokens": result["prompt_tokens"]+count}})
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True)
    parser.add_argument("--draft", help="optional assistant checkpoint for speculation")
    parser.add_argument("--target-revision")
    parser.add_argument("--draft-revision")
    parser.add_argument("--precision", choices=("nvfp4", "native_w4a4", "rowwise_w4a4", "adaptive_fp4", "dense"), default="nvfp4")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--token-limit", type=int, default=512)
    args = parser.parse_args()
    if args.token_limit < 1:
        parser.error("--token-limit must be positive")
    engine, _ = load_decoder(args.target, args.draft, args.target_revision, args.draft_revision, args.precision)
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(engine, args.target, args.token_limit)) as server:
        print(f"Serving on http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()

"""Exercise the local HTTP service and compare greedy generation on real prompts."""
import argparse
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
from threading import Thread
from urllib.request import Request, urlopen

import torch

from quanta_decode.generate import load_decoder
from quanta_decode.serve import handler_for
from quanta_decode.speculative.coupled import Policy


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", required=True)
    p.add_argument("--draft", required=True)
    p.add_argument("--precision", choices=("nvfp4", "native_w4a4", "rowwise_w4a4", "adaptive_fp4", "dense"),
                   default="nvfp4")
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--prompts", type=int, default=20)
    p.add_argument("--stock-prompts", type=int, default=3, help="also compare this many prompts to Transformers generate")
    p.add_argument("--tokens", type=int, default=128)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    questions = [json.loads(row)["question"] for row in args.dataset.read_text(encoding="utf-8").splitlines()][:args.prompts]
    if not questions or args.tokens <= 0 or args.stock_prompts < 0:
        p.error("positive budget and at least one prompt required")
    engine, layers = load_decoder(args.target, args.draft, precision=args.precision)
    report = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), dtype="float16", precision=args.precision,
                  target_revision=Path(args.target).name, draft_revision=Path(args.draft).name,
                  max_new_tokens=args.tokens, packed_projections=len(layers), cases=[])
    with ThreadingHTTPServer(("127.0.0.1", 0), handler_for(engine, "target", max(16, args.tokens))) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            base = f"http://127.0.0.1:{server.server_port}"
            with urlopen(base + "/health", timeout=30) as res:
                report["health"] = json.load(res)
            req = Request(base + "/v1/completions", data=json.dumps(dict(model="target", prompt=questions[0],
                          max_tokens=min(8, args.tokens), temperature=.8, reset=True, beta=.1,
                          relaxation_budget=.1)).encode(),
                          headers={"Content-Type": "application/json"})
            with urlopen(req, timeout=600) as response:
                report["http_completion"] = json.load(response)
            if not 0 <= report["http_completion"]["relaxation_spent"] <= .1:
                raise RuntimeError("completion exceeded its relaxation budget")
            req = Request(base + "/v1/completions", data=json.dumps(dict(model="target", prompt=questions[0],
                          max_tokens=args.tokens, temperature=0., adaptive_draft=True)).encode(),
                          headers={"Content-Type": "application/json"})
            with urlopen(req, timeout=600) as response:
                report["adaptive_http_completion"] = json.load(response)
        finally:
            server.shutdown()
            worker.join()
    for index, prompt in enumerate(questions):
        if index == 0:
            ids = []
            for policy in (Policy(reset=True), Policy(reset=True, beta=.1, relaxation_budget=0)):
                run = engine.generate(prompt, min(args.tokens, 24), 4, policy, 0)
                ids.append(run["token_ids"])
            report["zero_budget_identical"] = ids[0] == ids[1]
            if not report["zero_budget_identical"]:
                raise RuntimeError("zero budget changed stochastic output at the same seed")
        direct = engine.generate(prompt, args.tokens, 0, Policy(temperature=0.), 0)["token_ids"]
        if index == 0:
            http = report["adaptive_http_completion"]
            if (http["choices"][0]["text"] != engine.tokenizer.decode(direct, skip_special_tokens=True)
                    or http["usage"]["completion_tokens"] != len(direct)):
                raise RuntimeError("adaptive HTTP completion differs from target-only greedy output")
        block = engine.generate(prompt, args.tokens, 4, Policy(temperature=0.), 0)["token_ids"]
        matches = sum(a == b for a,b in zip(direct, block))
        report["cases"].append(dict(index=index, prompt=prompt, direct=direct, speculative=block,
                                    matches=matches, compared=max(len(direct),len(block))))
        if index < args.stock_prompts:
            inputs = engine.tokenizer(prompt, return_tensors="pt").to(engine.device)
            with torch.inference_mode():
                stock = engine.target.generate(**inputs, max_new_tokens=args.tokens, do_sample=False,
                                               pad_token_id=engine.tokenizer.eos_token_id)
            stock = stock[0, inputs.input_ids.size(1):].tolist()
            report["cases"][-1].update(transformers_greedy=stock,
                                       transformers_matches=sum(a == b for a, b in zip(direct, stock)),
                                       transformers_compared=max(len(direct), len(stock)))
        print(f"{index+1}/{len(questions)}: {matches} aligned tokens", flush=True)
        report["aligned_agreement"] = sum(r["matches"] for r in report["cases"])/sum(r["compared"] for r in report["cases"])
        report["identical_sequences"] = sum(r["direct"] == r["speculative"] for r in report["cases"])
        stock_cases = [r for r in report["cases"] if "transformers_greedy" in r]
        if stock_cases:
            report["transformers_aligned_agreement"] = (sum(r["transformers_matches"] for r in stock_cases) /
                                                       sum(r["transformers_compared"] for r in stock_cases))
        report["finished"] = len(report["cases"]) == len(questions)
        report["passes_99_percent"] = report["finished"] and report["aligned_agreement"] >= .99
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2)+"\n", encoding="utf-8")
    return int(not report["passes_99_percent"] or report.get("transformers_aligned_agreement", 1.) < .99)


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Check that one idle SGLang engine computes the same log-probs whatever the batch size. Run it on an engine that
started with random weights and then got every tensor from the trainer or a stand-in, before a run relies on it.

engine_output_check.py <engine url> <tokens.json> [limit]

decode:  N requests decode together (N = 1 to 512; sizes above --cuda-graph-max-bs-decode run without CUDA graphs); every
         sampled token is then scored again by prefill and the log-probs compared.
prefill: a prompt of L tokens scored alone against the same prompt inside a large batch.

aiter selects the MoE kernel by the number of tokens in the batch, so each size can run a different kernel. The
reference is always a prefill of over 6000 tokens. tokens.json is a list of {"input_ids": [...]} of real text, at least
16 entries of 9000 tokens. Exits 1 if a mean absolute difference exceeds the limit."""

import json
import random
import statistics
import sys
import threading
import time
import urllib.request

BATCHES = (1, 2, 4, 8, 16, 24, 32, 33, 40, 48, 64, 65, 96, 112, 128, 129, 160, 192, 224, 256, 257, 300, 384, 448, 512)
LENGTHS = (16, 32, 33, 64, 65, 128, 129, 256, 257, 512, 513, 1024, 1025, 2048, 2049, 4096)
PROMPT, GENERATE, FILLER, GROUP = 300, 64, 6000, 8000


def generate(url, prompts, new_tokens, **extra):
    body = {
        "input_ids": prompts,
        "sampling_params": {"max_new_tokens": new_tokens, "temperature": 1.0, "ignore_eos": True},
        "return_logprob": True,
        **extra,
    }
    request = urllib.request.Request(f"{url}/generate", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as r:
        return [x["meta_info"] for x in json.loads(r.read())]


def running(url):
    with urllib.request.urlopen(f"{url}/metrics", timeout=30) as r:
        lines = r.read().decode().splitlines()
    return max((float(x.split()[-1]) for x in lines if x.startswith("sglang:num_running_reqs{")), default=0)


class Check:
    def __init__(self, url, tokens, limit):
        self.url, self.limit, self.failed = url, limit, []
        with open(tokens) as f:
            self.text = [q["input_ids"][:9000] for q in json.load(f)]
        self.text = [t for t in self.text if len(t) == 9000]
        assert len(self.text) >= 16, "needs 16 token sequences of 9000"

    def prompt(self, i, length):
        """Real text behind a random first token, so that no prompt finds an earlier one in the prefix cache."""
        text, start = self.text[i % len(self.text)], 37 * (i // len(self.text)) + 700
        return [random.randrange(1000, 90000), *text[start : start + length - 1]]

    def score(self, sequences):
        """Log-prob of every token, from prefills of over FILLER tokens and under the 16384 of one prefill batch."""
        out, group = [], []
        for i, s in enumerate(sequences):
            group.append(s)
            if i + 1 == len(sequences) or sum(map(len, group)) + len(sequences[i + 1]) > GROUP:
                replies = generate(self.url, [self.prompt(0, FILLER), *group], 1, logprob_start_len=0)
                out += [[t[0] for t in r["input_token_logprobs"]] for r in replies[1:]]
                group = []
        return out

    def report(self, name, errors, note=""):
        mean = statistics.mean(errors)
        verdict = "ok" if mean <= self.limit else "WRONG"
        if verdict != "ok":
            self.failed.append(name)
        print(f"{name}: mean logprob error {mean:.3f} over {len(errors)} tokens{note}: {verdict}", flush=True)

    def decode(self, n):
        prompts = [self.prompt(i, PROMPT) for i in range(n)]
        generate(self.url, prompts, 1)  # cached prompts fit one prefill, so all requests decode together
        peak, stop = [0], threading.Event()

        def watch():
            while not stop.is_set():
                peak[0] = max(peak[0], running(self.url))
                time.sleep(0.05)

        thread = threading.Thread(target=watch)
        thread.start()
        replies = generate(self.url, prompts, GENERATE)
        stop.set()
        thread.join()
        sampled = [r["output_token_logprobs"] for r in replies]
        scored = self.score([p + [t[1] for t in s] for p, s in zip(prompts, sampled, strict=True)])
        # The first token comes from the prefill.
        errors = []
        for s, x in zip(sampled, scored, strict=True):
            errors += [abs(a[0] - b) for a, b in zip(s[1:], x[PROMPT + 1 :], strict=True)]
        self.report(f"decode, batch {n}", errors, f", up to {peak[0]:.0f} running")

    def prefill(self, length):
        errors = []
        for i in range(max(3, min(24, 2048 // length))):
            p = self.prompt(i + 1, length)
            alone = [t[0] for t in generate(self.url, [p], 1, logprob_start_len=0)[0]["input_token_logprobs"]]
            errors += [abs(a - b) for a, b in zip(alone[1:], self.score([p])[0][1:], strict=True)]
        self.report(f"prefill of {length} tokens", errors)


def main(url, tokens, limit="0.15"):
    random.seed(1)
    check = Check(url, tokens, float(limit))
    for n in BATCHES:
        check.decode(n)
    for length in LENGTHS:
        check.prefill(length)
    if check.failed:
        sys.exit(f"FAILED, over {check.limit}: " + "; ".join(check.failed))
    print(f"PASSED: every size is within {check.limit}")


if __name__ == "__main__":
    main(*sys.argv[1:])

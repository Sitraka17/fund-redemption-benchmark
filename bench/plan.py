"""python -m bench.plan try|full : the list of jobs, one per model and per part of the forecast days."""
import json
import sys

# model: number of parts for the full run, so that one part stays far below the limit of 6 hours on a free machine
MODELS = {
    "amazon/chronos-3-tiny": 4, "amazon/chronos-3-mini": 6, "amazon/chronos-3-small": 20, "amazon/chronos-2": 4,
    "mistralai/Timestral-5M": 2, "mistralai/Timestral-28M": 4, "mistralai/Timestral-123M": 12, "mistralai/Timestral-209M": 20,
}

if __name__ == "__main__":
    full = sys.argv[1] == "full"
    jobs = [{"model": m, "name": m.split("/")[1], "part": p, "parts": n if full else 1} for m, n in MODELS.items() for p in range(n if full else 1)]
    print("jobs=" + json.dumps(jobs))

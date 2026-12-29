"""Experimental local-neighborhood optimizer for square packing."""

import argparse
import json
import math

import numpy as np
from scipy.optimize import minimize

from src.portfolio import Portfolio
from src.scoring import container_length
from src.validator import validate_packing


def axes(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, s], [-s, c]])


def penetration(a, b):
    """SAT penetration depth, positive only for overlapping interiors."""
    delta = b[:2] - a[:2]
    aa = axes(a[2])
    bb = axes(b[2])
    directions = np.vstack((aa, bb))

    depths = []

    for direction in directions:
        ra = 0.5 * np.sum(np.abs(aa @ direction))
        rb = 0.5 * np.sum(np.abs(bb @ direction))

        depths.append(
            ra + rb - abs(np.dot(delta, direction))
        )

    return min(depths)


def objective(values, original, selected):
    candidate = original.copy()
    candidate[selected] = values.reshape(-1, 3)

    length = container_length(candidate)

    penalty = 0.0
    n = len(candidate)

    for i in range(n):
        for j in range(i + 1, n):
            depth = penetration(candidate[i], candidate[j])

            if depth > -1e-6:
                penalty += max(depth + 1e-6, 0.0) ** 2

    return length + 100.0 * penalty


def select_neighborhood(packing, rng, size, strategy):
    n = len(packing)
    size = min(size, n)

    if strategy == "random":
        return rng.choice(n, size=size, replace=False)

    if strategy == "boundary":
        extents = (
            np.abs(np.cos(packing[:, 2]))
            + np.abs(np.sin(packing[:, 2]))
        ) / 2

        left = packing[:, 0] - extents
        right = packing[:, 0] + extents
        bottom = packing[:, 1] - extents
        top = packing[:, 1] + extents

        distances = np.minimum.reduce([
            left - left.min(),
            right.max() - right,
            bottom - bottom.min(),
            top.max() - top,
        ])

        return np.argsort(distances)[:size]

    anchor = rng.integers(n)

    distances = np.linalg.norm(
        packing[:, :2] - packing[anchor, :2],
        axis=1,
    )

    return np.argsort(distances)[:size]


def optimize_puzzle(
    n,
    attempts=20,
    neighborhood_size=5,
    seed=42,
):
    rng = np.random.default_rng(seed + n)
    portfolio = Portfolio()

    best = portfolio.get(n)
    initial_L = container_length(best)
    best_L = initial_L

    strategies = ["random", "boundary", "cluster"]
    accepted = 0

    for attempt in range(attempts):
        strategy = strategies[attempt % len(strategies)]

        selected = select_neighborhood(
            best,
            rng,
            neighborhood_size,
            strategy,
        )

        initial = best[selected].copy()

        # Randomized restart.
        initial[:, :2] += rng.normal(
            0,
            0.15,
            size=(len(selected), 2),
        )

        initial[:, 2] += rng.normal(
            0,
            0.10,
            size=len(selected),
        )

        result = minimize(
            objective,
            initial.ravel(),
            args=(best, selected),
            method="Powell",
            options={
                "maxiter": 100,
                "maxfev": 3000,
                "xtol": 1e-4,
                "ftol": 1e-5,
            },
        )

        candidate = best.copy()
        candidate[selected] = result.x.reshape(-1, 3)

        # Small dilation creates numerical clearance.
        candidate[:, :2] *= 1.0000001

        candidate_L = container_length(candidate)

        if candidate_L >= best_L - 1e-9:
            continue

        try:
            validate_packing(
                candidate,
                tolerance=-1e-8,
            )
        except ValueError:
            continue

        accepted_candidate, _, _ = portfolio.add(
            n,
            candidate,
            source="neighborhood_v18",
        )

        if accepted_candidate:
            best = portfolio.get(n)
            best_L = container_length(best)
            accepted += 1

    return {
        "n": n,
        "initial_L": initial_L,
        "final_L": best_L,
        "accepted": accepted,
        "score_gain": (
            initial_L - best_L
        ) / math.sqrt(n),
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--puzzles",
        nargs="+",
        type=int,
        default=[6, 7, 11, 12],
    )

    parser.add_argument(
        "--attempts",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--neighborhood",
        type=int,
        default=5,
    )

    args = parser.parse_args()

    if args.attempts < 1 or args.neighborhood < 1:
        parser.error("attempts and neighborhood must be positive")

    if any(n < 1 or n > 1000 for n in args.puzzles):
        parser.error("puzzle sizes must be between 1 and 1000")

    results = []

    for n in args.puzzles:
        result = optimize_puzzle(
            n,
            attempts=args.attempts,
            neighborhood_size=args.neighborhood,
        )

        results.append(result)
        print(json.dumps(result), flush=True)

    print(
        "Total score gain:",
        sum(r["score_gain"] for r in results),
    )


if __name__ == "__main__":
    main()

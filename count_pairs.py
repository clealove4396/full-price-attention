"""Count ordered attention scores per image per head.

Along a line of length L, each location sees itself and each adjacent
pair contributes twice, once in each direction. That makes L + 2*(L-1)
or 3*L-2 ordered pairs. Row and column choices are independent.
"""

def count_pairs(height: int, width: int) -> tuple[int, int]:
    """Return (dense, local) score counts per image per head for an h x w grid."""
    if height <= 0 or width <= 0:
        raise ValueError("height and width must be positive")
    return (height * width) ** 2, (3 * height - 2) * (3 * width - 2)


if __name__ == "__main__":
    print(f"{'side':>5} {'tokens':>7} {'dense':>18} {'kept':>12} {'wasted %':>9}")
    for s in (4, 8, 16, 32, 64, 128):
        d, k = count_pairs(s, s)
        print(f"{s:>5} {s*s:>7} {d:>18} {k:>12} {100.0*(d-k)/d:>8.3f}%")

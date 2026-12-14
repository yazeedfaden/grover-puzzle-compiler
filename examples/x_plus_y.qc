// Two 2-bit numbers that add up to 3 (modulo 4), with x smaller than y.
// (3, 0) and (2, 1) also give 3 but fail x < y, so only (0, 3) and (1, 2) remain.
uint x : 2;
uint y : 2;
require x + y == 3;
require x < y;

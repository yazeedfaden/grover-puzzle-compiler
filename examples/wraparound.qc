// On a 2-bit register 3 + 1 wraps around to 0, so only x = 0 satisfies this.
uint x : 2;
require x == 3 + 1;

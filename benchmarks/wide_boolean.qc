// Four bits: one of p and q, one of r and s, and p differs from s.
uint p : 1;
uint q : 1;
uint r : 1;
uint s : 1;
require (p == 1 or q == 1) and (r == 1 or s == 1) and p != s;

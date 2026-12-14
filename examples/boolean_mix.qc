// Exactly one of p and q is set, and r differs from p.
uint p : 1;
uint q : 1;
uint r : 1;
require (p == 1 or q == 1) and not (p == 1 and q == 1);
require r != p;

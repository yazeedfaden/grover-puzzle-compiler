// Six bits all set, or g set with h clear.
uint a : 1; uint b : 1; uint c : 1; uint d : 1; uint e : 1; uint f : 1; uint g : 1; uint h : 1;
require (a == 1 and b == 1 and c == 1 and d == 1 and e == 1 and f == 1) or (g == 1 and h == 0);

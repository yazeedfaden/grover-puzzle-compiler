// x + y is not 3, and either z <= w or x is 3.
uint x : 2; uint y : 2; uint z : 2; uint w : 2;
require not (x + y == 3) and (z <= w or x == 3);

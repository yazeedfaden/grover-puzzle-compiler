// y <= 7 always holds and x + x is never odd; what remains is x < y and y != 3.
uint x : 3; uint y : 3;
require y <= 7 and x + x != 1;
require x < y;
require y != 3;

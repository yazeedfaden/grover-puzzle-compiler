// The register x appears on both sides of an equality.
uint x : 3; uint y : 3; uint z : 3;
require x + y == x + z;
require y != 1;
require z < 7;

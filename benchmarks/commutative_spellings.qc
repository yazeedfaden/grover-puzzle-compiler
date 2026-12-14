// The same sum written three ways.
uint x : 3;
uint y : 3;
require x + y == 4;
require y + x != 2;
require 4 == x + y or x < y;

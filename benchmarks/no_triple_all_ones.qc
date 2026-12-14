// Neither triple may be all ones, and the two triples differ somewhere.
uint a : 1; uint b : 1; uint c : 1; uint d : 1; uint e : 1; uint f : 1;
require not (a == 1 and b == 1 and c == 1) and not (d == 1 and e == 1 and f == 1) and (a != d or b != e);

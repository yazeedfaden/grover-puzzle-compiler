// a + b == a forces b = 0, and the second line then needs b = 2: no solutions.
uint a : 2; uint b : 2; uint c : 3;
require a + b == a;
require c + 1 == c + 4 or b == 2;

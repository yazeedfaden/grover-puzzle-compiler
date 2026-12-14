// Two 3-bit numbers whose sum is 7 or wraps to 0, with a and b different and a at most 5.
uint a : 3;
uint b : 3;
let sum = a + b;
let wrapped = sum == 7 or sum == 0;
require wrapped and not (a == b);
require a <= 5;

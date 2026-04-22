//gcc -Wall -O3 -lm -shared -o ../lib.so -fPIC main.c

//General Includes
#include <stdio.h>
#include <stdlib.h>

//Math
#include <math.h> //-lm

#define PI 3.14159265358979323846
#define INF (1.0/0.0)

#include "fnc.c"

#define GN 4.4987E-12 //[kpc^3/M_sun/Myr^2]
#include "disc.c"
#include "spheroid.c"
#undef GN

#include "test.c"

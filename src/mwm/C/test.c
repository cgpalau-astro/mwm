
double function(double t, double z) {
    return exp(-t)*fpow(t, z - 1.0);
}


double test_gamma(int n, double a, double b, double z) {
    return gq25_test(&function, n, a, b, z);
}

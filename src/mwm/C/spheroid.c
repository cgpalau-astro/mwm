
double integral_spheroid(double tau, int i, double x, double y, double z, double a, double q, double beta, double gamma, double rho_0, double xi, double rcut) {

    double c1 = 1.0 + tau;
    double c2 = 1.0 + tau;
    double c3 = q*q + tau;

    double S = sqrt(x*x/c1 + y*y/c2 + z*z/c3);

    double P = fpow(S/a, -gamma) * fpow(1.0 + S/a, gamma-beta);

    //In Agama this condition is rcut != Inf
    if (rcut != 0.0) { P *= exp(-fpow(S/rcut, xi)); }

    double f = P/sqrt(c1*c2*c3);

    if (i == 1) { return f/c1; }
    if (i == 2) { return f/c2; }
    if (i == 3) { return f/c3; }

    return -1;
}


double g_spheroid(int i, double x, double y, double z, double a, double q, double beta, double gamma, double rho_0, double xi, double rcut) {

    double f0 = gq25_spheroid(&integral_spheroid, 2,   0.0,  1.0E2, i, x, y, z, a, q, beta, gamma, rho_0, xi, rcut);
    double f1 = gq25_spheroid(&integral_spheroid, 2, 1.0E2,  1.0E4, i, x, y, z, a, q, beta, gamma, rho_0, xi, rcut);
    double f2 = gq25_spheroid(&integral_spheroid, 2, 1.0E4,  1.0E6, i, x, y, z, a, q, beta, gamma, rho_0, xi, rcut);
    double f3 = gq25_spheroid(&integral_spheroid, 2, 1.0E6,  1.0E8, i, x, y, z, a, q, beta, gamma, rho_0, xi, rcut);
    double f4 = gq25_spheroid(&integral_spheroid, 2, 1.0E8, 1.0E10, i, x, y, z, a, q, beta, gamma, rho_0, xi, rcut);

    double f = -2.0*PI*q*rho_0*GN * (f0 + f1 + f2 + f3 + f4);

    if (i == 1) { return f*x; }
    if (i == 2) { return f*y; }
    if (i == 3) { return f*z; }

    return -1;
}

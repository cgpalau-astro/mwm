//----------------------------------------------------------------------------

double mass_exp_disc(double sigma, double a) { return 2.0*PI*sigma*a*a; }

    
double integral_exp_disc_R(double tau, double R, double z, double a, double h) {
    double zabs = fabs(z);
    double c = tau*tau*a*a + 1.0;
    return j1(tau*R) * tau/sqrt(c*c*c) * ( exp(-tau*zabs) - h*tau*exp(-zabs/h) ) / (1.0 - tau*tau*h*h);
}


double g_R_exp_disc(double R, double z, double a, double h) {
    double f0 = gq25_exp_disc(&integral_exp_disc_R, 10,  0.0,  10.0, R, z, a, h);
    double f1 = gq25_exp_disc(&integral_exp_disc_R,  5, 10.0,  30.0, R, z, a, h);
    double f2 = gq25_exp_disc(&integral_exp_disc_R,  1, 30.0, 100.0, R, z, a, h);
    return f0 + f1 + f2;
}


double integral_exp_disc_z(double tau, double R, double z, double a, double h) {
    double zabs = fabs(z);
    double c = tau*tau*a*a + 1.0;
    return j0(tau*R) * tau/sqrt(c*c*c) * ( exp(-tau*zabs) - exp(-zabs/h) ) / (1.0 - tau*tau*h*h);
}


double g_z_exp_disc(double R, double z, double a, double h) {
    double f0 = gq25_exp_disc(&integral_exp_disc_z, 10,  0.0,  10.0, R, z, a, h);
    double f1 = gq25_exp_disc(&integral_exp_disc_z,  5, 10.0,  30.0, R, z, a, h);
    double f2 = gq25_exp_disc(&integral_exp_disc_z,  1, 30.0, 100.0, R, z, a, h);
    return f0 + f1 + f2;
}

double g_exp_disc(int i, double x, double y, double z, double sigma, double a, double h) {
    //Exponential disc
    double R = sqrt(x*x + y*y);
    double f = -GN * mass_exp_disc(sigma, a);

    if (i == 1) { return g_R_exp_disc(R, z, a, h) * f*x/R; }
    if (i == 2) { return g_R_exp_disc(R, z, a, h) * f*y/R; }
    if (i == 3) { return g_z_exp_disc(R, z, a, h) * f*sgn(z); }

    return -1;
}

//----------------------------------------------------------------------------

double g_mn_disc(int i, double x, double y, double z, double mass, double a, double h) {
    //Miyamoto-Nagai disc
    double R = sqrt(x*x + y*y);

    double f0 = sqrt(z*z + h*h);
    double f1 = a + f0;
    double f2 = sqrt(R*R + f1*f1);
    double f3 = -GN*mass/f2/f2/f2;

    if (i == 1) { return f3*x; }
    if (i == 2) { return f3*y; }
    if (i == 3) { return f3*f1/f0*z; }

    return -1;
}

//----------------------------------------------------------------------------

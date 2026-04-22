//----------------------------------------------------------------------------

double sgn(double x) { 
    if (x > 0.0) return 1.0;
    if (x < 0.0) return -1.0;
    return 0.0;
}

double fpow(double x, double y) {
    //Compute x^y for double
    return  exp(y*log(x));
}

//----------------------------------------------------------------------------
//Numerical integration Gauss Quadrature 25th order

#define vv1  -0.995556969790498097909
#define vv2  -0.976663921459517511498
#define vv3  -0.942974571228974339414
#define vv4  -0.894991997878275368851
#define vv5  -0.833442628760834001421
#define vv6  -0.759259263037357630577
#define vv7  -0.6735663684734683644851
#define vv8  -0.5776629302412229677237
#define vv9  -0.473002731445714960522
#define vv10 -0.3611723058093878377358
#define vv11 -0.2438668837209884320452
#define vv12 -0.122864692610710396387
#define vv13 0.0
#define vv14 0.122864692610710396387
#define vv15 0.243866883720988432045
#define vv16 0.3611723058093878377358
#define vv17 0.473002731445714960522
#define vv18 0.577662930241222967724
#define vv19 0.673566368473468364485
#define vv20 0.759259263037357630577
#define vv21 0.833442628760834001421
#define vv22 0.894991997878275368851
#define vv23 0.942974571228974339414
#define vv24 0.976663921459517511498
#define vv25 0.995556969790498097909

#define ww1  0.011393798501026287948
#define ww2  0.0263549866150321372619
#define ww3  0.040939156701306312656
#define ww4  0.054904695975835191926
#define ww5  0.0680383338123569172072
#define ww6  0.080140700335001018013
#define ww7  0.091028261982963649811
#define ww8  0.1005359490670506442022
#define ww9  0.108519624474263653116
#define ww10 0.1148582591457116483394
#define ww11 0.119455763535784772228
#define ww12 0.122242442990310041689
#define ww13 0.123176053726715451204
#define ww14 0.122242442990310041689
#define ww15 0.1194557635357847722282
#define ww16 0.114858259145711648339
#define ww17 0.108519624474263653116
#define ww18 0.100535949067050644202
#define ww19 0.091028261982963649811
#define ww20 0.080140700335001018013
#define ww21 0.06803833381235691720727
#define ww22 0.054904695975835191926
#define ww23 0.04093915670130631265562
#define ww24 0.026354986615032137262
#define ww25 0.011393798501026287948


static double VV[25] = {vv1,vv2,vv3,vv4,vv5,vv6,vv7,vv8,vv9,vv10,vv11,vv12,vv13,vv14,vv15,vv16,vv17,vv18,vv19,vv20,vv21,vv22,vv23,vv24,vv25};
static double WW[25] = {ww1,ww2,ww3,ww4,ww5,ww6,ww7,ww8,ww9,ww10,ww11,ww12,ww13,ww14,ww15,ww16,ww17,ww18,ww19,ww20,ww21,ww22,ww23,ww24,ww25};


double gq25_test(double (*f)(double, double), int n, double a, double b, double z) {
    int j, k;
    double h1, h2, s = 0;

    h1 = 0.5*(b-a)/n;

    for( j = 1; j <= n; j += 1 ) {

        h2 = a + 2.0*h1*j - h1;

        for( k = 0; k < 25; k += 1 ) {
            s += WW[k]*f(h1*VV[k] + h2, z);
        }
    }

    return h1*s;
}


double gq25_exp_disc(double (*f)(double, double, double, double, double), int n, double a, double b, double R, double z, double a1, double h) {
    int j, k;
    double h1, h2, s = 0;

    h1 = 0.5*(b-a)/n;

    for( j = 1; j <= n; j += 1 ) {

        h2 = a + 2.0*h1*j - h1;

        for( k = 0; k < 25; k += 1 ) {
            s += WW[k]*f(h1*VV[k] + h2, R, z, a1, h);
        }
    }

    return h1*s;
}


double gq25_spheroid(double (*f)(double, int, double, double, double, double, double, double, double, double, double, double), int n, double a, double b, int i, double x, double y, double z, double a1, double q, double beta, double gamma, double rho_0, double xi, double rcut) {
    int j, k;
    double h1, h2, s = 0;

    h1 = 0.5*(b - a)/n;

    for( j = 1; j <= n; j += 1 ) {

        h2 = a + 2.0*h1*j - h1;

        for( k = 0; k < 25; k += 1 ) {
            s += WW[k]*f(h1*VV[k] + h2, i, x, y, z, a1, q, beta, gamma, rho_0, xi, rcut);
        }
    }

    return h1*s;
}


#undef vv1  
#undef vv2  
#undef vv3  
#undef vv4  
#undef vv5  
#undef vv6  
#undef vv7  
#undef vv8  
#undef vv9  
#undef vv10 
#undef vv11 
#undef vv12 
#undef vv13 
#undef vv14 
#undef vv15 
#undef vv16 
#undef vv17 
#undef vv18 
#undef vv19 
#undef vv20 
#undef vv21 
#undef vv22 
#undef vv23 
#undef vv24 
#undef vv25 

#undef ww1  
#undef ww2  
#undef ww3  
#undef ww4  
#undef ww5  
#undef ww6  
#undef ww7  
#undef ww8  
#undef ww9  
#undef ww10 
#undef ww11 
#undef ww12 
#undef ww13 
#undef ww14 
#undef ww15 
#undef ww16 
#undef ww17 
#undef ww18 
#undef ww19 
#undef ww20 
#undef ww21 
#undef ww22 
#undef ww23 
#undef ww24 
#undef ww25

//----------------------------------------------------------------------------

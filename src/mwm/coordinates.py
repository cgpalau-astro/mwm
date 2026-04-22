import invi

#------------------------------------------------------------------------------------

def ICRS_to_plxICRS(w):
    """From ICRS to parallax-ICRS."""
    w[0] = 1.0/w[0]
    return w


def FSR_to_plxICRS(w_FSR, sun, v_LSR):
    """From FSR to parallax-ICRS."""

    w_ICRS = invi.coordinates.FSR_to_ICRS(w_FSR, sun, v_LSR)
    w_plxICRS = ICRS_to_plxICRS(w_ICRS)

    return w_plxICRS

#------------------------------------------------------------------------------------

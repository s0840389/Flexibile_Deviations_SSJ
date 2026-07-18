
import numpy as np
from sequence_jacobian import simple,solved


######################################################################
# Calibration
######################################################################

def MJMH_calibration():

    # Calibration for Steady State Solvent

    cali={}

    # Misc
    cali['amin']=0.0
    cali['amax']=850                              # Preiously 400... need to play around with this in practice to ensure non-negative valued measure and absence of "ceilings" effects
    cali['nA']=250                                # Preiously 250...

    #household
    cali['eis']=1.0
    cali['frisch']=0.5
    cali['borwedge']=0.00/4



    # Financial
    cali['rstar']=0.05/4                                              
    cali['r']=cali['rstar']
    cali['i']=cali['rstar']
    cali['ilag']=cali['rstar']

    cali['rp']=cali['rstar']

    # government
    cali['govT']=0.0
    cali['G']=0.16                                                  
    cali['gammatax']=0.10/4                                             # Respons of tax to gov deb per annum = 0.1
    cali['t_bond'] = 5                                             # Average duration of government bonds with long term debt (US Data)
    cali['delta_b'] = (1+cali['rstar']*4)*(1-1/cali['t_bond'])/4       # Implied decay rate of government bond with one-period bond.


    cali['q']=1/(1+cali['rstar']-cali['delta_b'])   # Price of bond with 5 year duration (decay factor = delta_b)

    cali['B']=0.42*4/cali['q']




    cali['xi']=0.065/4                                     # intermediation spread (quarterly)
    cali['rp'] = cali['r'] - cali['xi']            # return on illiquid asset (quarterly)
    cali['rill']=cali['r']
    cali['rill_ss']=cali['rill']


    # Intermediate firm with labour and capital inputs (cobb-douglass)
    cali['Y']=1
    cali['Z']=1
    cali['vp']=10                              # Kimball super-elasticity, as in Auclert


    # Capital firm (q theory)
    cali['delta']=0.053/4                           # Same calibration as in Auclert 2020 (quarterly?) 0.053 / 4
    cali['K']= 2.23*4                               # Capital to output ratio quarterly (=annual since it's a ratio)
                                                    # K_ann /4 / Y_ann /4 = K_ann/Y_ann = 2.23 as in Auclert
                                                    # Note since we set Y_quarterly = 1, then Y_ann = 4

    # Value of Final Firm / Share Price (=PV of Stream of Dividends)

    cali['pY']=3.82*4-cali['B']-cali['K']           # Setting it in order to target same moments of agg wealth as in Auclert


    # Shocks Calibration -- all set to zero for the solution and IRF matching routines
    # Since this implies eta_t=eps_t for all shocks, this allows use to recycle the Jacobian with respect 
    # to the innovations G['...']['eps_...'] -- which is unaffected by the VARMA shocks parameters as is G more generally -- 
    # for speeding up estimation.

    cali['rho_C']   = 0
    cali['rho_rp']  = 0
    cali['rho_z']   = 0
    cali['rho_g']   = 0
    cali['rho_p']   = 0                             # mode of posterior of the markup-p shock AR param
    cali['rho_w']   = 0                            # mode of posterior of the markup-w shock AR param
    cali['rho_r']   = 0                         
    cali['theta_p'] = 0                             # mode of posterior of the markup-p shock MA param
    cali['theta_w'] = 0                            # mode of posterior of the markup-w shock MA param


    # Asset Stocks Targeting

    # Agg Household Wealth: A + X = pY + B + pK
    # And A + X = 3.82*GDP_quarterly (4*GDP_annual)
    # Liquid wealth A is 23% of GDP

    # Fiscal-Monetary: Long Term Bonds


    cali['qstar'] = 1/(1+cali['rstar']-cali['delta_b'])   

    # Other Assets

    cali['A']=0.23*4                                               # agg liquid wealth 
    cali['X']=3.82*4 - cali['A']                               # agg wealth calibrated (annual) t0 382% of GDP Y, and liquid wealth to 23% of GDP
    
    cali['Xg']=1*cali['X']

    cali['xg1']=0.0270*cali['X']                               # set groups *aggregate* a_g's
    cali['xg2']=0.0700*cali['X']
    cali['xg3']=0.0700*cali['X']
    cali['xg4']=0.1300*cali['X']
    cali['xg5']=0.1220*cali['X']
    cali['xg6']=0.5800*cali['X']

    cali['pY']= 3.82*4 - cali['qstar']*cali['B'] - cali['K'] 

    cali['chi']=0.005 # calibrate value such that rational expectation gdp response =0.3pp in below IRF chat as

    cali['X_lag']=cali['Xg']                      # set groups *aggregate* a_g's lagged to steady state
    #cali['x2_lag']=cali['xg2']                      # set groups *aggregate* a_g's lagged to steady state
    #cali['x3_lag']=cali['xg3']                      # set groups *aggregate* a_g's lagged to steady state
    #cali['x4_lag']=cali['xg4']                      # set groups *aggregate* a_g's lagged to steady state
    #cali['x5_lag']=cali['xg5']                      # set groups *aggregate* a_g's lagged to steady state
    #cali['x6_lag']=cali['xg6']

    # Steady state distribution from illiquid to liquid account (=flow interest earnings on stationary illiquid portfolio)
    cali['d'] = cali['rill_ss']*cali['X']  


    # dynamic parameters (auclert 2020 calibration)
    cali['psi']=9.639                                 
    cali['phi']=1.50
    cali['phiy']=0.00
    cali['rhom']=0.890
    cali['zeta_p']=0.926                             # Calvo price stickiness
    cali['zeta_w']=0.899                             # Calvo wage stickiness
    cali['sigma_r']=0.057

    # dynamic parameters (parameters from auclert by email)
    cali['psi']=9.1518                                 
    cali['phi']=1.50
    cali['phiy']=0.00
    cali['rhom']=0.89450377
    cali['zeta_p']=0.935518                             # Calvo price stickiness
    cali['zeta_w']=0.94445                           # Calvo wage stickiness
    cali['sigma_r']=0.05043

    # forecast parameters

    return cali



##################################################################
# Steady State Block for MJMH HANK model
################################################################


@simple                                                          
def firmSS(Y, Z, K, alphah,NEss,r,pY, delta):
    r_k = r+delta
    hours = (Y/(Z*K(-1)**(1-alphah)))**(1/alphah)/NEss        # Previously hours = (Y/Z)**(1/alphah)/NEss 
    w= (Y-(r_k)*K(-1) - pY*r)/(hours*NEss)            # Real wage in steady state, no dependence on mu (to find it next)
    mu=1/w*alphah*Y/(hours*NEss)                              # Markup over mcs
    Div = (Y - w * hours*NEss-(r_k)*K(-1))            # Dividends redistribute disposable profits
    pi=0                                                      # p-inflation
    piw=0                                                     # w-inflation
    p=Div/r                                                   # price of stocks as in Auclert (equity) as value of the firm + boundary condition/TVC
    return w,Div,piw,pi,hours,p,mu,r_k

@simple
def df_shocker(eta_C):
    discount_shock = 1*eta_C.apply(np.exp)
    return discount_shock

@simple
def capital_firmSS(K, r, r_k, delta):
    I = delta*K(-1)                                           # Investment consistent with steady state path of capital
    Q = 1                                                     # Steady state tobin-q from optimality/FOC for investment, psi*(I/K(-1) - delta)+1
    Div_k = r_k*K(-1) - I                                     # - psi/2*(I/K(-1)-delta)**2*K(-1)    # Steady state dividend
    p_k = Div_k/r                                             # Steady state share price/value of the firm + TVC
    return I, Q, Div_k, p_k

# Price of bond with year duration set through decay factor = delta_b (see calibration)
@simple
def bond_price_ss(r,delta_b):
    qb = 1/(1+r-delta_b)      
    return qb
                                                 
# simplified fiscal policy side in steady state (target block here)
@simple
def fiscalSS_2a(Tax, B,G,Y,govT,Div, r_k, K, delta_b,qb): 
    Tax_res = G + (1+delta_b*qb)*B + govT - Tax*(Y-(r_k)*K(-1)-Div) - qb*B  # Gov't budget constraint with nominal debt level and expenditure given in steady state. Tax_res = (G+r * B+govT) - (Y*Tax-borwedge*ADMINUS(-1)) 
    rev = Tax*(Y-(r_k)*K(-1)) 
    return rev, Tax_res

@simple
def mkt_clearing_2a(A, C, X, Y, B,G,p,rp,r, p_k, I, Div, Div_k, psi, xi, rill, delta_b,qb):   

    asset_mkt_2a = A + X - qb*B - p - p_k                                                                      # Asset Market clearing. 
                                                                                                         # Where Demand for Assets = B + p + p_k; Supply = A + X 
    goods_mkt_2a = Y - C - G - I(-1) - psi/2*(I(-1)/I(-2)-1)**2*I(-1) - xi*A(-1)                            # Market clearing with investment I, transaction costs, financial intermediation cost for liquid asset
    
    fund_mkt_2a = (1 + rp + xi)*A(-1) + (1 + rill)*X(-1) - p - Div - p_k - Div_k - (1 + delta_b*qb)*B(-1)            # Funds market with 2a + intermed. cost for liq.
         
    return asset_mkt_2a, goods_mkt_2a,fund_mkt_2a


@simple
def resid_rk(K, mu, alphah, Y, r_k):
    r_k_res1 =  1/mu*(1-alphah)*Y/K(-1) - r_k           # Residual to zero at steady state for calibration of the rental rate (input to FirmSS): the rate at no arbitrage = market clearing rate for firm at target K/Y, given endogenous markup
    return r_k_res1                                     

@simple
def misc_ss_2a(G, beta1_annual, xg1, xg2, xg3, xg4, xg5, xg6,psi,rhom,zeta_p,zeta_w,Y,i,sigma_r):
    
    # Useful stuff
    Gss=G*1

    # Betas as Function of Reference Group -- intercept shifts as in Auclert et al. 2020

    beta2_annual = beta1_annual + 0.014
    beta3_annual = beta2_annual + 0.014 
    beta4_annual = beta3_annual + 0.013
    beta5_annual = beta4_annual + 0.004
    beta6_annual = beta5_annual + 0.025

    beta1 = beta1_annual**0.25
    beta2 = beta2_annual**0.25
    beta3 = beta3_annual**0.25
    beta4 = beta4_annual**0.25
    beta5 = beta5_annual**0.25
    beta6 = beta6_annual**0.25

    # Smets-Wouters VARMA Shocks -- Steady State/As. Stable Origin

    eta_C = 0
    eps_C = 0
    eta_z = 0
    eps_z = 0
    eta_g = 0
    eps_g = 0
    eta_rp = 0
    eps_rp = 0
    eta_r = 0
    eps_r = 0
    eta_p = 0
    eps_p = 0
    eta_w = 0
    eps_w = 0

    # Aggregator for illiquid wealth (steady state)

    X = xg1 + xg2 + xg3 + xg4 + xg5 + xg6

    # 

    CPIMICH=0
    GDPSPF=0
    CPISPF=0
    pi4=0
    Y04=Y*1
    i04=i*1

    epsMich=0
    epsSPF=0
    
    dy=0
    dc=0
    dInv=0
    dw=0

    FE_CPIMICH=0
    FE_CPISPF=0

    return Gss, beta1, beta2, beta3, beta4, beta5, beta6, eta_C, eta_z,eta_g,eta_rp,eta_r,eta_p, eta_w, eps_C, eps_rp, eps_z, eps_r, eps_g, eps_p, eps_w, X, CPIMICH, GDPSPF, CPISPF, Y04, i04, epsMich, epsSPF, dy, dc, dInv, dw,pi4, FE_CPIMICH, FE_CPISPF
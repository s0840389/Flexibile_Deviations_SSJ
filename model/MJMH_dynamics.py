# HANK2A AGGREGATE BLOCKS (DYNAMIC DAG)

from math import pi
import numpy as np
from sequence_jacobian import simple,solved



def dynamic_blocks(ss0):


    @simple
    def illiquid_lom_new(rill, X,d ):


        X_res = (1+rill)*X(-1) - d - X

        return X_res
    

    @simple
    def distribution_policy(xexp, rill_ss, chi, Xg):
        
        d = rill_ss/(1+rill_ss)*xexp + chi*(xexp  -  (1+rill_ss)*Xg)


        return d

    # next the "expectations lom" for illiquid asset with infrequent updating probability (1-theta) + boundary conditions on steady state expectations
    # modelled by a bernoulli trial. Alternatively, can view as recursive equation with (backward) solution the average over expectations updating histories in 
    # Auclert's paper (i.e. over a geometric distribution)

    @solved(unknowns={'xexp': ss0['X']}, targets=['xexp_res'], solver="brentq")
    def xexp_maker(X, xexp, theta, rill):

        xexp_res = (1-theta)*(1+rill)*X(-1) + theta*xexp(-1) - xexp
 
        return xexp_res
    
    #.      (unknowns)
    # Idea: illiquid asset and rate + inattention --> cross-sectional exp. on portfolio --> distribution policy --> HH problem
    #                                                                                   --> illiquid LOM residual --> unkowns                                                                                                                                  


    # Note when theta = 0 --> frictionless updating and FIRE portfolio expectations xexp_g = (1+r)x_g(t-1).
    # Then combined in solved block breaking down cyclicity.

    # AGGREGATE SHOCKS: SMETS & WOUTERS (2007) VARMA(1,1)
    # Note all shocks converge to zero as mean and deterministic steady state value. 
    # Some enter DSGE equations linearly (eta_p, eta_w, eta_m) while others non-linearly as exp(X). This is such that
    # At the steady state, they converge to the requisite values in the correspondend linearised or nonlinear equation
    # E.g. G=G_ss*exp(eta_g)--> G 
    # E.g. exp(eta_m)--> 1 consistent with a deterministic taylor rule/no noise at steady state (not that it matters with zero inflation) etc

    @solved(unknowns={'eta_C': 0.0,'eta_z':0,'eta_g':0,'eta_rp':0, 'eta_r':0, 'eta_p':0, 'eta_w':0}, targets=['eta_C_res', 'eta_z_res','eta_g_res','eta_rp_res','eta_r_res','eta_p_res','eta_w_res'], solver="brentq")
    def VARMAshocks(eta_C, eta_z,eta_g,eta_rp,eta_r,eta_p,eta_w, rho_C, rho_rp, rho_z, rho_r, rho_g, rho_p, rho_w, theta_p, theta_w, eps_C, eps_rp, eps_z, eps_r, eps_g, eps_p, eps_w):
        
        eta_C_res=rho_C*eta_C(-1) + eps_C - eta_C                             # AR log-normal transitory "discount rate" shock (risk premium shock I)
        eta_rp_res=rho_rp*eta_rp(-1)+eps_rp-eta_rp                            # AR log-normal transitory "investment incentive" shock (risk premium shock II)  
        eta_z_res=rho_z*eta_z(-1)+eps_z-eta_z                                 # AR log-normal transitory TFP shock                    
        eta_r_res=rho_r*eta_r(-1)+eps_r-eta_r                                 # AR log-normal transitory monetary shock (tightening)
        eta_g_res=rho_g*eta_g(-1)+eps_g-eta_g                                 # AR log-normal temporary gov expenditure shock
        eta_p_res = rho_p*eta_p(-1) + eps_p - theta_p*eps_p(-1) - eta_p       # ARMA Cost push shock / linearised markup disturbance
        eta_w_res = rho_w*eta_w(-1) + eps_w - theta_w*eps_w(-1) - eta_w       # ARMA NKPC-w shock / linearised union markup disturbance
        
        return eta_C_res, eta_z_res,eta_g_res,eta_rp_res,eta_r_res,eta_p_res,eta_w_res

    @simple
    def firm(Y,K,alphah,NEss, delta,eta_z,w):
        Z=1*eta_z.apply(np.exp)                                           # TFP shock   
        hours = (Y/(Z*K(-1)**(1-alphah)))**(1/alphah)/NEss                # Worked hours distributed by union at market clearing
        mc=w/(alphah*Y/(hours*NEss))                                      # Marginal cost at market clearing wage when firm optimises
        r_k = mc*(1-alphah)*Y/(K(-1))                                     # Rental rate
        Div = (1-mc)*Y                                                    # Real disposable/after tax dividends
        return hours,Div,Z,mc,r_k

    @simple
    def capital_firm(Q, K, I, psi, delta,r_k,r,eta_rp):
        K_res = I(-1) + (1-delta)*K(-1) - K                               # Timing is period in which variable is chosen
        I_res = 1 + psi/2*(I/I(-1)-1)**2 + psi*(I/I(-1)-1)*(I/I(-1)) - psi/(1+r(+1)+eta_rp(+1))*(I(+1)/I-1)*(I(+1)/I)**2 - Q
        Q_res = 1/(1+r(+1)+eta_rp(+1))*(r_k(+2)+(1-delta)*Q(+1)) - Q
        Div_k = r_k*K(-1) - I(-1) - psi/2*(I(-1)/I(-2)-1)**2*I(-1)
        Inv = I(-1)
        return K_res, I_res, Q_res, Div_k, Inv


    @simple
    def mkt_clearing_2a_dyn(A, C, X, Y, B,G,p,rp, r, p_k, I, Div, Div_k, psi, xi, rill, delta_b, qb,Inv,w,pi, CPISPF, CPIMICH, epsSPF, epsMich):   
        asset_mkt_2a = A + X - qb*B - p - p_k                                                                      # Asset Market clearing.                                                                                                      
        goods_mkt_2a = Y - C - G - I(-1) - psi/2*(I(-1)/I(-2)-1)**2*I(-1) - xi*A(-1)                             # Market clearing with investment I, transaction costs, financial intermediation cost for liquid asset
        fund_mkt_2a = (1 + rp + xi)*A(-1) + (1 + rill)*X(-1) - p - Div - p_k - Div_k - (1 + delta_b*qb)*B(-1)     # Funds market with 2a + intermed. cost for liq.
        
        dy=Y.apply(np.log)-Y(-1).apply(np.log)
        dc=C.apply(np.log)-C(-1).apply(np.log)
        dInv=Inv.apply(np.log)-Inv(-1).apply(np.log)
        dw=w.apply(np.log)-w(-1).apply(np.log)
        
        FE_CPISPF= pi+pi(-1)+pi(-2)+pi(-3) - CPISPF(-3)
        FE_CPIMICH= pi+pi(-1)+pi(-2)+pi(-3) - CPIMICH(-3)


        return asset_mkt_2a, goods_mkt_2a,fund_mkt_2a, dy, dc, dInv, dw, FE_CPISPF, FE_CPIMICH


    @solved(unknowns={'piw': 0, 'pi':0}, targets=['piw_res', 'res_pi'], solver="brentq")
    def pcs(piw,betabar,MRSC,MRSH,vp,epsil,zeta_w,zeta_p,phil,pi,w,r,mc,mc_ss, eta_p, eta_w, r_ss,epsip):              
        
        piw_res = pi(-1) + ((1-zeta_w)*(1-betabar*zeta_w)/zeta_w)*(epsil)/(epsil+vp-1)*(phil*MRSH/MRSC -(epsil-1)/(epsil)) + betabar*(piw(+1)-pi)+eta_w - piw # wage philips curve

        res_pi=   pi(-1) + ((1-zeta_p)*(1-zeta_p/(1+r_ss))/zeta_p)*(epsip)/(epsip+vp-1)*(mc-(epsip-1)/(epsip)) +  1/(1+r)*(pi(+1)-pi) +eta_p - pi  # price philips curve
        
        res_w =  (w*(1+pi)).apply(np.log) - w(-1).apply(np.log) - piw              
        
        return piw_res,res_pi,res_w

    @solved(unknowns={'i': ss0['i']}, targets=['i_res'], solver="brentq")
    def monetary(i,rstar, phi,phiy,rhom,eta_r,pi,r,Y,Yss):
        i_res=(rstar+pi*phi+phiy*(Y-Yss)/Yss)*(1-rhom)+i(-1)*rhom+eta_r-i
        #r_res=1+r-(1+i(-1))/(1+pi)                                                          # so the ex ante rate is r(+1)
        r_res=1+r-(1+i)/(1+pi(+1))  
        ilag=i(-1)  
        return i_res,r_res,ilag

    @solved(unknowns={'qb': ss0['qb']}, targets=['qb_res'], solver="brentq")
    def asset_pricing_2a(xi, qb, delta_b, r, rill):                                                                                                                       # Return on illiquid asset
        rp = r(-1) - xi                                                                          # Return on cash deposits/liquid asset with intermediation cost
        qb_res = qb*(1+r) - (1+delta_b*qb(+1))                                            # Price of bond with decay factor delta_b (5 years maturity), now consistent with other stoch. asset pricing equations
        return rp, qb_res        
                                                                     
    @solved(unknowns={'p': ss0['p'] , 'p_k': ss0['p_k']}, targets=['p_res', 'p_k_res'], solver="brentq")
    def fund(Div,p,eta_rp, p_k, Div_k,r):                                                            
        p_res=(1+ r + eta_rp)*p-p(+1)-Div(+1)                                              # No Arbitrage condition (1), share price of Intermediate Firm
        p_k_res = (1+ r+eta_rp)*p_k-p_k(+1)-Div_k(+1)                                    # No Arbitrage condition (2), share price of Capital Firm
        return p_res, p_k_res                                                               

    # Note "investment" shocks comes about from risk-premium shock (what kickstarts transmission?):
    # An expansion in the risk premium drives up the real rate (similarly to monetary tightening).
    # this is what affects the incentive to invest.                                                                            

    @simple
    def fiscal_bal_2a(Yss,Tax, B, r, Gss,govT,Y, r_k, K, eta_g, delta_b, qb,Div):
        G=Gss+Yss*eta_g  
        Tax_res= (G + (1+delta_b*qb)*B(-1) + govT - qb*B)/(Y-(r_k)*K(-1)-Div) - Tax
        return Tax_res,G


    @solved(unknowns={'B': ss0['B']}, targets=['B_res'], solver="brentq")
    def fiscal_2a(qb_ss,qb,delta_b,r_k,K,Tax,B,gammatax,Taxss,Bss,Yss,Y,govT,Div,eta_g,Gss,govTss):

        GovT=govTss*1+0.0

        G=Gss + Yss*eta_g               # implying (G(t) - Gss)/Gss ~= Yss*g

        B_res=1/qb*(G+(1+delta_b*qb)*B(-1) + govT - Tax*(Y-(r_k)*K(-1)-Div)) - B

        Tax_res = Taxss+gammatax*qb_ss*(B(-1)-Bss)/Yss - Tax

        return B_res,Tax_res,GovT,G
    

    @solved(unknowns={'GDPSPF': 1.0,'Y04': 1.0,'i04': ss0['i'],'CPISPF': 4*ss0['pi'],'CPIMICH': 4*ss0['pi']}, targets=['GDPSPF_res','Y04_res','i04_res','CPISPF_res','CPIMICH_res'], solver="brentq")
    def forecast_block(Y,pi,i,GDPSPF,Y04,i04,CPISPF,CPIMICH,epsMich,epsSPF):
        #GDPSPF_res = (Y(+3)/Y(-1)-1)-GDPSPF # to compare versus SPF
        GDPSPF_res = Y(+4)-GDPSPF # to compare versus SPF


        CPISPF_res = pi(+3)+pi(+2)+pi(+1)+pi +epsSPF - CPISPF  # to compare versus SPF
        CPIMICH_res = pi(+3)+pi(+2)+pi(+1)+pi+epsMich - CPIMICH  # to compare versus MICH
        pi4 = pi(+3)+pi(+2)+pi(+1)+pi  # 4-quarter ahead inflation forecast

        Y04_res = Y(+4) - Y04  # 4-quarter ahead level forecast
        i04_res = i(+4) - i04  # 4-quarter ahead level forecast

        
        return GDPSPF_res, Y04_res, i04_res, CPISPF_res, CPIMICH_res,pi4

    return  capital_firm, firm, illiquid_lom_new, distribution_policy, xexp_maker, fund, monetary, asset_pricing_2a, fiscal_2a, pcs, mkt_clearing_2a_dyn, VARMAshocks,forecast_block
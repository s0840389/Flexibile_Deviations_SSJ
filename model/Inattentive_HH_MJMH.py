#### ALTERNATIVE SETUP to MJMH_household to implement inattention ####
######################################################################

# Using similar setup to Auclert's DAG... without solved block

#    main changes:
#        - No need to keep track of second asset conditional on the distribution term d(g,t)
#        - Does not take illiquid asset portfolio (and rate) as input, only takes distribution policy d(g,t)
#        - Does not output illiquid asset policy (x's). Instead, this is dealt with separately through a solved block
#                - This needs an adjustment in the hatmaker (HH aggregator)
#        - Minor changes to illiquid lom
#        - With inattention on illiquid asset portfolio, sticky expectations implemented for that block separately

# 1. Import modules

import numpy as np
from numba import njit, prange   

from sequence_jacobian import het

from sequence_jacobian.utilities.discretize import nonlinspace

from sequence_jacobian.blocks.het_block import HetBlock
from sequence_jacobian import misc,interpolate     


### CORE OF HH Block ###

def hh_init2a_new(rp, eis, a_hat_grid, z_grid, hours, w, Tax, govT, nZ, 
                  e1, e2, e3, e4, e5, e6, d):                                                                            # Initialisation condition for the backward iteration problem (Va)
    
    a_grid=a_hat_grid
    nA = len(a_grid)
    coh = np.zeros((nZ*6, nA))
    
    # Cash on Hand

    coh[:nZ, :] = d*0.027/0.5 +(1+rp)*a_grid[np.newaxis, :] + hours*w*(1-Tax)*e1/0.5*z_grid[:nZ, np.newaxis]+govT
    coh[nZ:2*nZ, :] = d*0.07/0.2 +(1+rp)*a_grid[np.newaxis, :] + hours*w*(1-Tax)*e2/0.2*z_grid[nZ:2*nZ, np.newaxis]+govT
    coh[2*nZ:3*nZ, :] = d*0.07/0.1 +(1+rp)*a_grid[np.newaxis, :] + hours*w*(1-Tax)*e3/0.1*z_grid[2*nZ:3*nZ, np.newaxis]+govT
    coh[3*nZ:4*nZ, :] = d*0.13/0.1 +(1+rp)*a_grid[np.newaxis, :] + hours*w*(1-Tax)*e4/0.1*z_grid[3*nZ:4*nZ, np.newaxis]+govT
    coh[4*nZ:5*nZ, :] = d*0.122/0.05 +(1+rp)*a_grid[np.newaxis, :] + hours*w*(1-Tax)*e5/0.05*z_grid[4*nZ:5*nZ, np.newaxis]+govT
    coh[5*nZ:6*nZ, :] = d*0.58/0.05 +(1+rp)*a_grid[np.newaxis, :] + hours*w*(1-Tax)*e6/0.05*z_grid[5*nZ:6*nZ, np.newaxis]+govT

    # Shadow Price / Marginal Value of Liquid Asset Holding 

    Va = (1 + rp) * (0.1 * coh) ** (-1 / eis)

    return Va  

@het(exogenous='Pi', policy='a_hat', backward='Va', backward_init=hh_init2a_new)
def hh2a_simple_new(Va_p, a_hat_grid, z_grid, rp, hours, w, Tax, govT, beta1, beta2, beta3, beta4, beta5, beta6, 
                d, e1, e2, e3, e4, e5, e6, eis, nZ, discount_shock):
    
    """Single backward iteration step using endogenous gridpoint method for households with CRRA utility.
    Parameters for 2 assets -- simpler implementation with aggregate inputs
    """

    a_grid=a_hat_grid
    Er = rp                                                                 # ex ante rate (liquid assets/deposits)                                                          # ex ante rate (illiquid) 
    
    # Pre allocate for efficiency

    uc_nextgrid_a = np.zeros_like(Va_p)                                     # MUC                            
    a_hat = np.zeros_like(Va_p)                                             # liquid asset portfolio
    c_hat = np.zeros_like(Va_p)                                             # consumption policy

    # 1. FOCs Liquid Assets --> MU from consumption not on grid c(z,a)

    uc_nextgrid_a[:nZ,:] = discount_shock*beta1 * Va_p[:nZ, :]                     # Asset Group 1      
    uc_nextgrid_a[nZ:2*nZ,:] = discount_shock*beta2 * Va_p[nZ:2*nZ, :]             # Asset Group 2 
    uc_nextgrid_a[2*nZ:3*nZ,:] = discount_shock*beta3 * Va_p[2*nZ:3*nZ, :]         # Asset Group 3 
    uc_nextgrid_a[3*nZ:4*nZ,:] = discount_shock*beta4 * Va_p[3*nZ:4*nZ, :]         # Asset Group 4 
    uc_nextgrid_a[4*nZ:5*nZ,:] = discount_shock*beta5 * Va_p[4*nZ:5*nZ, :]         # Asset Group 5 
    uc_nextgrid_a[5*nZ:6*nZ,:] = discount_shock*beta6 * Va_p[5*nZ:6*nZ, :]         # Asset Group 6 

    c_nextgrid = uc_nextgrid_a ** (-eis)                                        # Optimal policies c(z,a)

    # 2. Conversion illiquid to illiquid policy + illiquid asset policy -- (note axis order is z, a)

    # Group-level to Individual

      
    # 2. Optimal liquid asset policy a'(e,a,x) from spline/interpolation conditional on illiquid to liquid conversion
    

    coh2a=np.zeros_like(a_hat)                          # 'cash-on-hand' on grid
    y_hat=np.zeros_like(coh2a)

    y_hat[:nZ,:] =        hours*w *(1-Tax)*e1/0.5*z_grid[:nZ, np.newaxis]
    y_hat[nZ:2*nZ,:] =    hours*w *(1-Tax)*e2/0.2*z_grid[nZ:2*nZ, np.newaxis]
    y_hat[2*nZ:3*nZ,:] =  hours*w *(1-Tax)*e3/0.1*z_grid[2*nZ:3*nZ, np.newaxis]
    y_hat[3*nZ:4*nZ,:] =  hours*w *(1-Tax)*e4/0.1*z_grid[3*nZ:4*nZ, np.newaxis]
    y_hat[4*nZ:5*nZ,:] =  hours*w *(1-Tax)*e5/0.05*z_grid[4*nZ:5*nZ, np.newaxis] 
    y_hat[5*nZ:6*nZ,:] =  hours*w *(1-Tax)*e6/0.05*z_grid[5*nZ:6*nZ, np.newaxis]
 
    coh2a[:nZ,:] = d*0.027/0.5+(1+Er)*a_grid[np.newaxis, :] + y_hat[:nZ,:] + govT
    coh2a[nZ:2*nZ,:] = d*0.07/0.2+(1+Er)*a_grid[np.newaxis, :] + y_hat[nZ:2*nZ,:] + govT
    coh2a[2*nZ:3*nZ,:] = d*0.07/0.1+(1+Er)*a_grid[np.newaxis, :] + y_hat[2*nZ:3*nZ,:] + govT
    coh2a[3*nZ:4*nZ,:] = d*0.13/0.1+(1+Er)*a_grid[np.newaxis, :] + y_hat[3*nZ:4*nZ,:] + govT
    coh2a[4*nZ:5*nZ,:] = d*0.122/0.05+(1+Er)*a_grid[np.newaxis, :] + y_hat[4*nZ:5*nZ,:] + govT
    coh2a[5*nZ:6*nZ,:] = d*0.58/0.05+(1+Er)*a_grid[np.newaxis, :] + y_hat[5*nZ:6*nZ,:] + govT

    a_hat = interpolate.interpolate_y(c_nextgrid + a_grid, coh2a, a_grid)
    misc.setmin(a_hat, a_grid[0])                                                              # constraint liquid asset 
    c_hat = coh2a - a_hat                                                                          # optimal policy c*(e,a,x)

    # 3. Envelope Conditions

    Va = (1 + Er) * c_hat ** (-1 / eis)

    # Re-Weightings (For Aggregation) done next as separate output (@hatmaker)

    return Va, a_hat, c_hat, y_hat

def make_grid2a_simple(z_gride,Pie, amin, amax, nA):
 
    z_grid=np.concatenate((z_gride,z_gride,z_gride,z_gride,z_gride,z_gride))
    zero_block = np.zeros_like(Pie)                                                                             # 33 x 33
    #zero_block = np.ones_like(Pie)*0.00000000001

    Pi=np.vstack((np.column_stack((Pie, zero_block, zero_block, zero_block, zero_block, zero_block)), 
                  np.column_stack((zero_block, Pie, zero_block, zero_block, zero_block, zero_block)), 
                  np.column_stack((zero_block, zero_block, Pie, zero_block, zero_block, zero_block)), 
                  np.column_stack((zero_block, zero_block, zero_block, Pie, zero_block, zero_block)), 
                  np.column_stack((zero_block, zero_block, zero_block, zero_block, Pie, zero_block)), 
                  np.column_stack((zero_block, zero_block, zero_block, zero_block, zero_block, Pie))))
    
    e_group,v_group=np.linalg.eig(Pie.T)
    pi_group_z = np.real(v_group[:, np.isclose(np.imag(e_group), 0) & np.isclose(np.real(e_group), 1)])
    pi_group_z /= pi_group_z.sum()                                        # Normalize the unit eigenvalue eigenvector so that the within-group distribution P(z|G) sums to one
    pi_group_z=pi_group_z.flatten()
    NE_group = np.sum(pi_group_z*z_gride)                                         # un-scaled mean productivity (around group intercept, same for all Gs)

    G1 = np.ones_like(pi_group_z)*0.50                        # nZ x 1. First group has density 0.50%
    G2 = np.ones_like(G1)*0.20
    G3 = np.ones_like(G2)*0.10
    G4 = np.ones_like(G3)*0.10
    G5 = np.ones_like(G4)*0.05
    G6 = np.ones_like(G5)*0.05
    GGs = np.concatenate((G1, G2, G3, G4, G5, G6))       # nZnG x 1

    pi_z = np.concatenate((pi_group_z, pi_group_z, pi_group_z, pi_group_z, pi_group_z, pi_group_z))                 #P(z|G)     
    pi_z = pi_z*GGs                                                                                                 #P(z,G)=P(z|G)P(G)
    pi_z = pi_z.flatten() 
    NE=np.sum(pi_z*z_grid)

    a_hat_grid = nonlinspace(amax, nA, 1.6, amin = amin)   # normalized grid for first asset, nA points and boundary condition amin
    

    nZ = len(z_gride)                                                            # for later
    
    return z_grid, pi_z, Pi, a_hat_grid, NE, NE_group, nZ, pi_group_z

# next function outputs the rescaling factors so that aggregate group income hits an arbitrary target distribution of income in steady state.
# using the distribution in Micro Jumps, Macro Humps paper.

### HETEROGENEOUS AGENTS INPUTS ###

def make_intercepts():

    # Let aggregate disposable labour income Z = ∫(1-Tax)*w*hours*z P(dz) = (1-Tax)*w*hours*NE
    # At steady state Z = (1-Tax_ss)*w_ss*hours_ss*NE_ss

    # gshares = [0.267, 0.183, 0.108, 0.144, 0.110, 0.188]

    # We define Y_j = gshare_j*Z_ss                                        group j aggregate income
    # For each group G, integrating over measure we want (everything at steady state note):
    # ∫_G e_j (1-Tax)*w*hours*z P(dz) = Y_j
    # e_j(1-Tax)*w*hours ∫_G z P(dz)= Y_j                                  since e_j*(1-Tax)*w*hours is constant for households in group G
    # e_j(1-Tax)*w*hours * NE = Y_j                                        by construction of the grid -- identical for all groups
    # e_j = g_share_j * Z_ss / [(1-Tax)*w*hours*NE_group]
    # e_j = g_share_j * NE_ss/NE_group
    # By construction NE_ss = NE_group, hence scaling factor is just share in aggregate income

    # Check, for each G, in fact:
    # ∫_G g_share_j (1-Tax)*w*hours*z P(dz) = g_share*Z

    # Hence:
    e1 = 0.267*1
    e2 = 0.183*1
    e3 = 0.108*1
    e4 = 0.144*1
    e5 = 0.110*1
    e6 = 0.188*1

    return e1, e2, e3, e4, e5, e6

### HETEROGENEOUS AGENTS OUTPUTS ###

def labor_supply_2a(c_hat,eis,z_grid,hours,w,Tax,frisch):
    mrsc_hat=c_hat ** (-1 / eis)*z_grid[:, np.newaxis]*w*(1-Tax)            # Marginal rate of substitution (consumption component)
    mrsh_hat=np.ones_like(mrsc_hat)*hours**(1/frisch)                       # Marginal rate of substitution (labour/hours component)

    # For re-weighting via hat-maker/aggregator

    return mrsc_hat,mrsh_hat

    # As noted labour supply at household level is determined by aggregate demand for labour (distributed to household by union), in turn depending on aggregate demand, with the union setting the 
    # Nominal Wage/Wage Inflation. The outputs of this block are for computing the respective components in the wage phillips curve.

def assetDemand(a):
    #borrowing
    adminus=np.zeros_like(a)
    adminus[a<0]=a[a<0]
    
    return adminus      


# This is our equivalent of the HH aggregator in Auclert's DAG file. No need now to aggregate over illiquid portfolio policy as this
# is not tracked in household problem.

def hatmaker(c_hat, a_hat, y_hat, mrsc_hat, mrsh_hat, D, nZ, nA, e1, e2, e3, e4, e5, e6):
    """ Inputs:
        Reweighting in the presence of a block diagonal matrix with permanent heterogeneity.
    """

    c = np.zeros_like(c_hat)
    a = np.zeros_like(a_hat)
    ys = np.zeros_like(y_hat)

    #scal = 0.16666666769                                                # Equal weights to all groups i.e. P(Z) in notation below
    
    # For scaling the idea is:

    # Let P(dz, da) the stationary distribution over the grid 
    # Where by construction of the solver 
    # ∫_A P(dz,da) = ∫_A L(dz|da)P(da) = P(Z)
    # We want to average/aggregate over the target distribution F(Z) instead of P(Z) (i.e. P(Z)xPop_Shares)
    # Then note that if we define
    # P(a,z)  = L(a|z)P(z)
    # Where L(da | z) is the conditional distribution of the asset given state z, which is not affected by the weight attached to z.
    # Then if we define a variable

    # ahat(a,z) = a'(a, z) / P(z) * F(z)

    # ∫ ahat(a,z) P(da, dz) = ∫ a(a,z)/P(dz) P(da, dz) * F(dz) = ∫ a(a,z) L(da|dz) F(dz) = ∫ a(a,z) F(da, dz)

    # That is we can aggregate a(a,z) over some re-scaled distribution F(dz) by integrating the transformed variable ahat(z,a) over the
    # original distribution

    scal1 = D[0:nZ,:].sum() 
    scal2 = D[nZ:2*nZ,:].sum() 
    scal3 = D[2*nZ:3*nZ,:].sum() 
    scal4 = D[3*nZ:4*nZ,:].sum() 
    scal5 = D[4*nZ:5*nZ,:].sum() 
    scal6 = D[5*nZ:6*nZ,:].sum()          

    # Rescaled Liquid Asset Policy

    a[:nZ,:] = a_hat[:nZ,:]/scal1*0.5
    a[nZ:2*nZ,:] = a_hat[nZ:2*nZ,:]/scal2*0.2
    a[2*nZ:3*nZ,:] = a_hat[2*nZ:3*nZ,:]/scal3*0.1
    a[3*nZ:4*nZ,:] = a_hat[3*nZ:4*nZ,:]/scal4*0.1
    a[4*nZ:5*nZ,:] = a_hat[4*nZ:5*nZ,:]/scal5*0.05
    a[5*nZ:6*nZ,:] = a_hat[5*nZ:6*nZ,:]/scal6*0.05
   
    # Rescaled Consumption Policy

    c[:nZ,:] = c_hat[:nZ,:]/scal1*0.5
    c[nZ:2*nZ,:] = c_hat[nZ:2*nZ,:]/scal2*0.2
    c[2*nZ:3*nZ,:] = c_hat[2*nZ:3*nZ,:]/scal3*0.1
    c[3*nZ:4*nZ,:] = c_hat[3*nZ:4*nZ,:]/scal4*0.1
    c[4*nZ:5*nZ,:] = c_hat[4*nZ:5*nZ,:]/scal5*0.05
    c[5*nZ:6*nZ,:] = c_hat[5*nZ:6*nZ,:]/scal6*0.05

    # Rescaled Income Flow (For Checks)

    ys[:nZ,:] = y_hat[:nZ,:]/scal1*0.5
    ys[nZ:2*nZ,:] = y_hat[nZ:2*nZ,:]/scal2*0.2
    ys[2*nZ:3*nZ,:] = y_hat[2*nZ:3*nZ,:]/scal3*0.1
    ys[3*nZ:4*nZ,:] = y_hat[3*nZ:4*nZ,:]/scal4*0.1
    ys[4*nZ:5*nZ,:] = y_hat[4*nZ:5*nZ,:]/scal5*0.05
    ys[5*nZ:6*nZ,:] = y_hat[5*nZ:6*nZ,:]/scal6*0.05

    # Marginal Rates of Substitution

    mrsc=np.zeros_like(mrsc_hat)
    mrsh=np.zeros_like(mrsh_hat)

    mrsc[:nZ,:] = mrsc_hat[:nZ,:]/scal1*0.5*e1/0.5
    mrsc[nZ:2*nZ,:] = mrsc_hat[nZ:2*nZ,:]/scal2*0.2*e2/0.2
    mrsc[2*nZ:3*nZ,:] = mrsc_hat[2*nZ:3*nZ,:]/scal3*0.1*e3/0.1
    mrsc[3*nZ:4*nZ,:] = mrsc_hat[3*nZ:4*nZ,:]/scal4*0.1*e4/0.1
    mrsc[4*nZ:5*nZ,:] = mrsc_hat[4*nZ:5*nZ,:]/scal5*0.05*e5/0.05
    mrsc[5*nZ:6*nZ,:] = mrsc_hat[5*nZ:6*nZ,:]/scal6*0.05*e6/0.05

    mrsh[:nZ,:] = mrsh_hat[:nZ,:]/scal1*0.5
    mrsh[nZ:2*nZ,:] = mrsh_hat[nZ:2*nZ,:]/scal2*0.2
    mrsh[2*nZ:3*nZ,:] = mrsh_hat[2*nZ:3*nZ,:]/scal3*0.1
    mrsh[3*nZ:4*nZ,:] = mrsh_hat[3*nZ:4*nZ,:]/scal4*0.1
    mrsh[4*nZ:5*nZ,:] = mrsh_hat[4*nZ:5*nZ,:]/scal5*0.05
    mrsh[5*nZ:6*nZ,:] = mrsh_hat[5*nZ:6*nZ,:]/scal6*0.05

    return c, a, ys, mrsc, mrsh 
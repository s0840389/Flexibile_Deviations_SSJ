#################################################################################################################
## CONSOLIDATED AUX FUNCTIONS FILE
#################################################################################################################
# c. Lenney, J., Rosso, B.

from sequence_jacobian import het # functions

from sequence_jacobian.classes import SteadyStateDict, JacobianDict

from sequence_jacobian.blocks.het_block import HetBlock
from typing import  Dict, Optional, List
from matplotlib import pyplot as plt


from sequence_jacobian.classes import SteadyStateDict, JacobianDict
from sequence_jacobian.blocks.support.het_support import CombinedTransition

from numba import njit,prange

import copy

import numpy as np

import random

from behave_algo import redform_jacob, stick_jacob_sel                          # module for IRF matching with behavioural and sticky exp + same for LL DSGE

import math
#################################################################################################################
## List
#################################################################################################################

# 1. Functions for getting fake-news matrix and Jacobian recombination

# 2. IRF Matching One Asset, , All Expectations Models

# 3. IRF Matching Two Asset, All Expectations Models

# 4. Likelihood Based Estimation 

#    4.0 Priors and Posterior Likelihood
#    4.1. One Asset Likelihood
#    4.2. Two Asset Likelihood



#################################################################################################################
#################################################################################################################
## Functions for getting fake news matrix
#################################################################################################################
#################################################################################################################

def _jacobianplusF2(self, ss, inputs, outputs, T, h=1E-4, twosided=False):
        ss = self.extract_ss_dict(ss)
        outputs = self.M_outputs.inv @ outputs

        # step 0: preliminary processing of steady state
        exog = self.make_exog_law_of_motion(ss)
        endog = self.make_endog_law_of_motion(ss)
        differentiable_backward_fun, differentiable_hetinputs, differentiable_hetoutputs = self.jac_backward_prelim(ss, h, exog, twosided)
        law_of_motion = CombinedTransition([exog, endog]).forward_shockable(ss['Dbeg'])
        exog_by_output = {k: exog.expectation_shockable(ss[k]) for k in outputs | self.backward}

        # step 1 of fake news algorithm
        # compute curlyY and curlyD (backward iteration) for each input i
        curlyYs, curlyDs = {}, {}
        for i in inputs:
            curlyYs[i], curlyDs[i] = self.backward_fakenews(i, outputs, T, differentiable_backward_fun,
                                                                      differentiable_hetinputs, differentiable_hetoutputs,
                                                                      law_of_motion, exog_by_output)

        # step 2 of fake news algorithm
        # compute expectation vectors curlyE for each outcome o
        curlyPs = {}
        for o in outputs:
            curlyPs[o] = self.expectation_vectors(ss[o], T-1, law_of_motion)

        # steps 3-4 of fake news algorithm
        # make fake news matrix and Jacobian for each outcome-input pair
        F, J = {}, {}
        for o in outputs:
            for i in inputs:
                if o.upper() not in F:
                    F[o.upper()] = {}
                if o.upper() not in J:
                    J[o.upper()] = {}
                F[o.upper()][i] = HetBlock.build_F(curlyYs[i][o], curlyDs[i], curlyPs[o])
                J[o.upper()][i] = HetBlock.J_from_F(F[o.upper()][i])

        return JacobianDict(J, name=self.name, T=T),JacobianDict(F, name=self.name, T=T)




def jacobianplusF2(self, ss: SteadyStateDict, inputs: List[str],
            outputs: Optional[List[str]] = None,
            T: Optional[int] = None, Js: Dict[str, JacobianDict] = {},
            options: Dict[str, dict] = {}, **kwargs) -> JacobianDict:
    """Calculate a partial equilibrium Jacobian to a set of `input` shocks at a steady state `ss`."""
    own_options = self.get_options(options, kwargs, 'jacobian')
    inputs = self.make_ordered_set(inputs)
    outputs, _ = self.process_outputs(ss, {}, self.make_ordered_set(outputs))

    J, F = self._jacobianplusF2(self.M.inv @ ss, self.M.inv @ inputs, self.M.inv @ outputs, T=T,**own_options)

    return J, F  # Return both J and F

@njit
def JtoF(Jyp):
    '''Function to convert Jacobian back to Fake news matrix'''
    T=Jyp.shape[0]

    Fyp=np.zeros((T,T))

    Fyp[0,:]=Jyp[0,:]
    Fyp[:,0]=Jyp[:,0]

    for i in range(1,T):
        Fyp[i,1:]=Jyp[i,1:]-Jyp[i-1,0:T-1]

    return Fyp


def JtoFdict(Jk):
    '''Function to convert Jacobian dictionary back to Fake news matrix dictionary'''
    Fk=copy.deepcopy(Jk)

    for i in Jk.outputs:
        for j in Jk.inputs:
                try:
                    Fk[i][j]=JtoF(Jk[i][j])
                except Exception:
                    pass
    return Fk




#################################################################################################################
#################################################################################################################
## ESTIMATION FUNCTIONS
#################################################################################################################
#################################################################################################################

def reverse_ztest(array_hi, array_lo, cv):
    """Inputs:
            - array_hi          array containing upper bound of CI/CS on LP IRFs
            - array_lo          array containing lower bound of CI/CS on LP IRFs
            - cv                critical value (two-sided). Default 1.96 for 5% significance level.

        Outputs:
            - mus               mean LP/IRF
            - SDs               standard deviations array (for construction of weighting matrices via getsigma)
    """

    SDs = (array_hi - array_lo)/(2*cv)
    mus = (array_hi + array_lo)/2

    return mus, SDs

def plevel(x):
    f=np.cumprod(x+1)-1
    return f


def getsigma(IRFtarget_SD):

    # Note that target W matrix has first t diagonal entries corresponding to the T sd entries of the first variable IRF.
    # But numpy uses row-major style (opposite to MATLAB which is column-major or fortran style), hence to flatten we operate on the transpose of the SD matrix, shaped N x T
    # so that flattening results in the correct object to pass to the IRF loss computation.

    W = IRFtarget_SD.T**2                                                       # Sd to variances (N_series x T series), diagonal
    W = W.flatten()                                                             # (N_series x Tseries) x 1 vector of LP variances
    W = np.diag(W)                                                              # Diagonal covariance matrix (Sigma in Auclert)

    return W




##########################################################################################################################################################################################################
# Functions for SIMULATED ANNEALING for Minimising Functions
##########################################################################################################################################################################################################

def simann_HANK(temperature, stepsize_vector, init_draw, bounds, max_iter, 
               modssin, hh_jacobian, hh_fakenews, dynmod, irftarget, irftarget_SD, unknowns_list, targets_list, exogenous_list, T):
    
    # Simulate Annealing based Estimation, stochastic procedure for minimisation of the IRF loss.


    ############## 1. Initial Conditions and Loss at r = 0 ##############

    best_draw = init_draw
    optim_func, simann_modirfs, modss, simann_Gmatched, hhJk = dynIRFs(init_draw, modssin,hh_jacobian, hh_fakenews,dynmod,irftarget,irftarget_SD,unknowns_list,targets_list,exogenous_list,T,Etype='hh')
    current_draw, current_optim = best_draw, optim_func
    scores = [optim_func]
    func_eval=np.zeros(max_iter)
    acceptances=np.zeros(max_iter)
    acceptance_count=0
    draw_count=0
    number_trials = 0 
    ############## 2. Simulated Annaling Loop for r= 1 ,..., R-1 ##################

    #for draw_count in range(max_iter):

    while draw_count<max_iter:
                                                                 
        temp = temperature/float(1+draw_count)                                            
        nbr = current_draw[:]                               
        
        # Procedure 1 U_update: Randomise parameter choice for single parameter updates/draws (univ. update)
        #index = random.randint(0, len(current_draw)-1)                                    

        # Procedure 2 M_update: All parameters updated independently (multiv. update)

        for index in range(len(nbr)):
            nbr[index]=nbr[index] + random.uniform(-stepsize_vector, stepsize_vector)

        # Enforce boundary conditions: if outside, reject (accept with probability zero) and draw again
        check1 = sum(nbr >= bounds.lb)
        check2 = sum(nbr <= bounds.ub)

        if check1 == len(nbr):
            if check2 == len(nbr): 
        
                
                candidate_draw = nbr
                candidate_optim, candidate_modirfs = irfloss_4simann(candidate_draw, modssin,hh_jacobian, hh_fakenews,dynmod,irftarget,irftarget_SD,unknowns_list,targets_list,exogenous_list,T,Etype='hh')

        # Probabilistic updating note we are minimising

        # Computation of Metropolis Acceptance Criterion for candidate optim > current optim (=1 otherwise)

                if candidate_optim < current_optim or random.uniform(0,1)< np.exp((current_optim - candidate_optim)/temp):
                    current_draw, current_optim = candidate_draw, candidate_optim
                    acceptance_count=acceptance_count+1
                    acceptances[draw_count]=1

            # Simulated Annealing Solvent Update

                    if current_optim < optim_func:
                        best_draw, optim_func = current_draw, current_optim
                        scores.append(optim_func)
                        simann_modirfs=candidate_modirfs                                        # Save IRFs as well
   
                
                func_eval[draw_count]=current_optim
                draw_count+=1
                
        # implies if not attained minimum and random uniform draw below threshold, no update.
            else: 
                number_trials+=1
        else:
            number_trials+=1

        if number_trials>30:                                                                    # Manually advance loop if too many (30) unsuccesful draws per iteration
            draw_count+=1
            number_trials=0                                                                     # Reset unsucc. counter for next iteration

        # Resample the draw until it does not violate the boundaries
            
        if draw_count % 20 == 0:
        #print(f"Iteration {draw_count}, Current Temperature {temp:.3f}, Running Optimum {optim_func:.5f}")
            print("Iteration:")
            print(draw_count)
            print('Current Temperature is')
            print(temp)
            print('Current Achieved Minimum is')
            print(optim_func)

    acc_ratio = acceptance_count/draw_count*100
    return best_draw, optim_func, scores, acc_ratio, simann_modirfs, acceptances, func_eval


# for the purely sticky case

def simann_HANK_sticky(temperature, stepsize_vector, init_draw, bounds, max_iter, 
               modssin, hh_jacobian, hh_fakenews, dynmod, irftarget, irftarget_SD, unknowns_list, targets_list, exogenous_list, T):
    
    # Simulate Annealing based Estimation, stochastic procedure for minimisation of the IRF loss.


    ############## 1. Initial Conditions and Loss at r = 0 ##############

    best_draw = init_draw
    optim_func, simann_modirfs, modss, simann_Gmatched, hhJk = dynIRFs_sticky(init_draw, modssin,hh_jacobian, hh_fakenews,dynmod,irftarget,irftarget_SD,unknowns_list,targets_list,exogenous_list,T,Etype='hh')
    current_draw, current_optim = best_draw, optim_func
    scores = [optim_func]
    func_eval=np.zeros(max_iter)
    acceptances=np.zeros(max_iter)
    acceptance_count=0
    draw_count=0
    number_trials = 0 
    ############## 2. Simulated Annaling Loop for r= 1 ,..., R ##################

    #for draw_count in range(max_iter):

    while draw_count<max_iter:
                                                                 
        temp = temperature/float(1+draw_count)                                            
        nbr = current_draw[:]                               
        
        # Procedure 1 U_update: Randomise parameter choice for single parameter updates/draws (univ. update)
        #index = random.randint(0, len(current_draw)-1)                                    

        # Procedure 2 M_update: All parameters updated independently (multiv. update)

        for index in range(len(nbr)):
            nbr[index]=nbr[index] + random.uniform(-stepsize_vector, stepsize_vector)

        # Enforce boundary conditions: if outside, reject (accept with probability zero) and draw again
        check1 = sum(nbr >= bounds.lb)
        check2 = sum(nbr <= bounds.ub)

        if check1 == len(nbr):
            if check2 == len(nbr): 
        
                candidate_draw = nbr
                candidate_optim, candidate_modirfs = irfloss_4simann_sticky(candidate_draw, modssin,hh_jacobian, hh_fakenews,dynmod,irftarget,irftarget_SD,unknowns_list,targets_list,exogenous_list,T,Etype='hh')

        # Probabilistic updating note we are minimising

        # Computation of Metropolis Acceptance Criterion for candidate optim > current optim (=1 otherwise)

                if candidate_optim < current_optim or random.uniform(0,1)< np.exp((current_optim - candidate_optim)/temp):
                    current_draw, current_optim = candidate_draw, candidate_optim
                    acceptance_count=acceptance_count+1
                    acceptances[draw_count]=1

            # Simulated Annealing Solvent Update

                    if current_optim < optim_func:
                        best_draw, optim_func = current_draw, current_optim
                        scores.append(optim_func)
                        simann_modirfs=candidate_modirfs                                        # Save IRFs as well
                        
                
                func_eval[draw_count]=current_optim
                draw_count+=1
                
        # implies if not attained minimum and random uniform draw below threshold, no update.
            else: 
                number_trials+=1
        else:
            number_trials+=1

        if number_trials>30:                                                                    # Manually advance loop if too many (30) unsuccesful draws per iteration
            draw_count+=1
            number_trials=0                                                                     # Reset unsucc. counter for next iteration

        # Resample the draw until it does not violate the boundaries
            
        if draw_count % 20 == 0:
        #print(f"Iteration {draw_count}, Current Temperature {temp:.3f}, Running Optimum {optim_func:.5f}")
            print("Iteration:")
            print(draw_count)
            print('Current Temperature is')
            print(temp)
            print('Current Achieved Minimum is')
            print(optim_func)

    acc_ratio = acceptance_count/draw_count*100
    return best_draw, optim_func, scores, acc_ratio, simann_modirfs, acceptances, func_eval

def irfloss_4simann(x,modssin,hhJk,hhFk,dynmod,irftarget,irftarget_SD,unknowns,targets,exogenous,T,Etype='hh'):

    irflossV,modirfs,modssout,Gsolve,hhJk=dynIRFs(x,modssin,hhJk,hhFk,dynmod,irftarget,irftarget_SD,unknowns,targets,exogenous,T,Etype)

    return irflossV, modirfs

def irfloss_4simann_sticky(x,modssin,hhJk,hhFk,dynmod,irftarget,irftarget_SD,unknowns,targets,exogenous,T,Etype='hh'):

    irflossV_sticky,modirfs_sticky,modssout_sticky,Gsolve_sticky,hhJk_sticky=dynIRFs_sticky(x,modssin,hhJk,hhFk,dynmod,irftarget,irftarget_SD,unknowns,targets,exogenous,T,Etype)

    return irflossV_sticky, modirfs_sticky

#IRF2yr=0*IRFi

    #for tt in range(irfH):
    #    IRF2yr[tt]=np.sum(IRFi[tt:tt+8])*0.5
    
    #IRF2yr=IRF2yr[0:irfH]
    #model_2yr=scal*IRF2yr

# Implements a probabilistic algorithm for posterior mode search problem / maximisation of the posterior likelihood via simulated annealing,
# as an alternative to differentiation-based climbing/directed search methods implemented in off the shelf nonlinear programming solvers.


def simulated_annealing_DSGE(init_draw, 
                             data,
                             outputs_obs,
                             bound_cond, 
                             temperature, 
                             max_draw,
                             stepsize_vector,
                             a,
                             dists, 
                             args1, 
                             args2,  
                             DSGE_mod, 
                             unknowns, 
                             targets, 
                             exogenous, 
                             Jk, 
                             Fk, 
                             modssin, 
                             T, 
                             exp_type, 
                             ):
    
    # Unpack as needed

    Y = data
    stepsize = stepsize_vector[:]

    # Get negative of posterior likelihood L(theta|Y) at the initialised draw (for minimisation)

    current_draw = init_draw
    current_func = LL_DSGE(current_draw, Y, outputs_obs, dists, args1, args2, DSGE_mod, unknowns, targets, exogenous, Jk, Fk, modssin, T, exp_type)
    best_draw = current_draw
    best_func = current_func
    counter = 0
    inner_counter = 0
    
    # Simulated annealing loop

    # 1. New draw of estimand parameter vector

    while counter<max_draw+1:

        temp = temperature/float(1+a*counter)                          # Modified fast temperature reduction
        nbr = current_draw[:]   


        # Draw neighbour/new parameter vector from markov transition kernel Q(theta'|theta)=U(-v+theta, v+theta)

        for k in range(len(current_draw)):

            nbr[k] += random.uniform(-stepsize[k], stepsize[k])
        
        candid_draw = nbr

    # 2. Enforce boundary conditions: if sampling outside bounds, re-sample up to 50 times until failing the draw.

        check1 = sum(nbr >= bound_cond.lb)
        check2 = sum(nbr <= bound_cond.ub)

        if check1 < len(candid_draw):
            if check2 < len(candid_draw):
                
                # 3. Updating Step

                candid_func = LL_DSGE(current_draw, Y, outputs_obs, dists, args1, args2, DSGE_mod, unknowns, targets, exogenous, Jk, Fk, modssin, T, exp_type)

                    # Test 1                        # Test 2 (note candid_func > current_func | test 2 event)
                
                if candid_func < current_func or random.uniform(0,1)<np.exp((current_func-candid_func)/temp):
                    current_draw = candid_draw
                    current_func = candid_func

                    if current_func < best_func:                    # Update optimiser/(best) central estimate
                        best_draw=current_draw
                        best_func=current_func

                else:
                    current_draw = current_draw
                    current_func = current_func                     

                inner_counter=0
                counter+=1                                          # Exiting condition for successful draw

            else:

                if inner_counter<51:
                    current_draw=current_draw
                    current_func=current_func
                    inner_counter+=1                                # Resample
                else:
                    current_draw=current_draw
                    current_func=current_func
                    inner_counter=0
                    counter+=1                                      # Exiting condition for unsuccessful draw

        else:
            
            if inner_counter<51:
                current_draw=current_draw
                current_func=current_func
                inner_counter+=1                                    # Resample
            else:
                current_draw=current_draw
                current_func=current_func
                inner_counter=0
                counter+=1                                          # Exiting condition for successful draw

    return best_draw, best_func

def var_AR(rho, sigma):

    vvar = (sigma**2)/(1-rho**2)

    return vvar

def var_ARMA(rho, sigma, thetta):
    theta = -thetta                                                     # the Smets-Wouters shock have MA components entering with a minus sign, as opposed to the canonic form where it enters with a +. Here we just account for this by a change of variable.
    vvarma = ((1+2*rho*theta+theta**2)*(sigma**2))/(1-rho**2)

    return vvarma

###################################################################################################################################
# BAYESIAN ESTIMATION with Robust MCMC SAMPLER
###################################################################################################################################

from scipy.stats import multivariate_normal as mvnorm
import math

def BayesMCMC(fun, theta0, maxdraw, bounds, epss, method):

    """  fun         posterior likelihood (LL_DSGE) at draw
        theta0      initial draw
        maxdraw     maximum number of draws for MCMC sequence
        bounds      bounds on the parameter space, must be a Bounds object (scipy) with .ub, .lb attributes
        method      Supported: 'rw' or 'adaptive' for simle and adaptive random walk MH respectively
                    in any case epss is a constant used to scale covariance of proposal distribution
        Outputs

        MCMCseq     MC of draws
        FUNseq      MC of fun evals

        in correct format to pass to the Bayes_analysis function for re-sampling and giving distribution of objects.
    """
    # Coded in the style of K. Nimark and C. Sims

    

    # Phase 1. Initialisation of MCMC Routine
    
    c_draw = theta0
    lpostdraw = -1e+200                                                # set it so that first draw is always accepted (Nimark style)
    epss = epss
    vscale = np.diag(np.abs(theta0))*epss + 0.00001*np.eye(len(theta0))
    vmean = np.zeros_like(theta0)

    # Preallocate storage
    MCMCseq = np.zeros((len(theta0),maxdraw))                              # MCMC draws sequence (n_params x n_draws)
    #FUNCseq = np.zeros((maxdraw,1))                                       # MCMC fun evals sequence

    OutsideProp=np.zeros((maxdraw,1))                                     # Matrices that keep track of drawss outside LB and UB 
    SwitchesProp=np.zeros((maxdraw,1))                                    # Matrices that keep track of switches (acceptances)

    if method == 'adaptive':
        adaptive_RWMH = 1
        prop_cov_chain = np.eye(len(theta0)) * epss                                     # Adaptive RWMH intialise cov matrix of proposal distribution
        mean_chain = theta0.copy()                                                      # Initialize mean for adaptive covariance

        #prop_cov_chain = theta0[:,np.newaxis]@theta0[np.newaxis, :]

    else:
        adaptive_RWMH = 0
        
    q=0                                                                   # Number of draws outside parameter boundaries
    pswitch=0                                                             # Number of switches (acceptances) for AR stats

    # Phase 2. Metropolis-Hastings Loop

    for iterr in range(maxdraw):

        # Draw new parameter vector from Gaussian kernel centred at old draw and compute posterior log-likelihood (note this includes log priors already)
        
        if adaptive_RWMH == 0:                                                           # non-adaptive RWMH
            newdraw = c_draw + np.random.multivariate_normal(vmean, vscale) 

        elif adaptive_RWMH == 1:
            if iterr > 0:
                
                # epss is c in usual notation

                vscale_adapt = epss * prop_cov_chain + 1e-8 * np.eye(len(theta0))         # Add small diagonal term for numerical stability

            else:
                
                vscale_adapt = vscale                                                     # Use initial scale for first iteration

            newdraw = c_draw + np.random.multivariate_normal(vmean, vscale_adapt)         # adaptive RWMH

            if iterr == 0:

                print("Adaptive RWMH")

        # Impose bounds and Metropolis-compute step

        check1 = np.all(newdraw >= bounds.lb)                        
        check2 = np.all(newdraw <= bounds.ub)
        
        if check1 == 1:
            if check2 == 1:

                lpostnew = fun(newdraw)
                
                lpostnew = -1*lpostnew                             # LL_DSGE output is negative of LL for integration with np.minimise, here we need original
                
                # Compute log of asymmetrical gaussian kernels/prop distibution ratios, for robustness
                # q(theta(s-1) | theta(s)) / q(theta(s) | theta(s-1))

                # where with adaptive RWMH, q(theta(s) | theta(k)) = N(theta(k), epss*S(k)/(k+1))

                if adaptive_RWMH == 1 and iterr > 0:

                    old_mean = mean_chain.copy()
                    mean_chain = (iterr * mean_chain + newdraw) / (iterr + 1)

                    #newcov = (iterr) / (iterr+1) * prop_cov_chain + newdraw.reshape(-1, 1)@newdraw.reshape(1, -1) / (iterr+1)
                    newcov = (iterr) / (iterr+1) * prop_cov_chain + (newdraw - old_mean).reshape(-1, 1) @ (newdraw - mean_chain).reshape(1, -1) / (iterr+1)

                if adaptive_RWMH == 1 and iterr == 0:
                
                    #old_mean = mean_chain.copy()
                    #mean_chain = newdraw
                    newcov = newdraw.reshape(-1, 1) @ newdraw.reshape(1, -1)

                if adaptive_RWMH == 1 and iterr > 0:

                    lrat = np.log(mvnorm.pdf(c_draw, newdraw, epss * newcov + 1e-8 * np.eye(len(theta0))))-np.log(mvnorm.pdf(newdraw, c_draw, epss * prop_cov_chain + 1e-8 * np.eye(len(theta0))))
                
                if adaptive_RWMH == 1  and iterr == 0:                                      # first draw always accepted

                    lrat = 0

                elif adaptive_RWMH == 0:

                    lrat =  0                                    # since proposal distributions are symmetric

                # Log- Metropolis Statistic

                laccprob = lpostnew - lpostdraw + lrat     

                #laccprob = lpostnew - lpostdraw

            else:

                q = q + 1                                           # Update count of bound violations
                laccprob = -1e+200                           # Set acceptance probability low enough to reject draw a.s. 

        else:
            q = q + 1                                           # Update count of bound violations
            laccprob = -1e+200                           # Set acceptance probability low enough to reject draw a.s.        

            
        # Probabilistic A-R
            
        if np.log(np.random.uniform(0,1)) < laccprob:
            c_draw = 1*newdraw
            lpostdraw = 1*lpostnew
            pswitch = pswitch + 1
            #print("Accept")
            
        else:
            c_draw = 1*c_draw 
            lpostdraw = 1*lpostdraw
            #print("Reject")

        # CHANGED Weldford's Online Algorithm:
        # Recursive update of covariance for proposal distribution for next draw (Adaptive MCMC)

            # next draw uses the covariance estimate after the last draw.
            # need to be careful as Python counts from 0 rather than 1.
                # Let S(k) indicate the sum of outer products of draws up to and including the current draw k.
                # Note that the actual count of the draw is k+1.
                # Then the estimator of the vcov matrix is S(k)/(k+1)

                # for draw 0, i.e. the 1st draw, this is the outer product of the drawn vector at the first draw i.e. draw 0. S(0)/1
                # for draw 1, i.e. the second draw, this is the outer product of the drawn vector at the second draw i.e. draw 1. S(1)/2
                # Recursively, the variance post-draw used as the vcov matrix for the proposal distribution is given by
                # V(k) = S(k)/k+1

                # With Welford's online algorithm, recursively computed as
                # 
                # V(k)*(k+1) = S(k) = S(k-1) + < theta, theta >
                # V(k)*(k+1) = V(k-1)*k + < theta, theta >

                # Yielding the online updating with correct indexing:

                # V(k) = V(k-1)*k/(k+1) + < theta, theta >/(k+1)

                # Note as k-->infinity this converges to V(k) = V(k-1) = V(k-2) ...
                # Which is asymptotically consistent for the variance of the (convergent portion) MC

        if adaptive_RWMH == 1 and iterr > 0:

            # Update running mean
            old_mean = mean_chain.copy()
            mean_chain = (iterr * mean_chain + c_draw) / (iterr + 1)
            
            # Update covariance using Welford's online algorithm

            # prop_cov_chain = (iterr - 1) / iterr * prop_cov_chain + (c_draw - old_mean).reshape(-1, 1) @ (c_draw - mean_chain).reshape(1, -1) / iterr
            
            # Using Nimark's version without recrusive mean of MCMC

            prop_cov_chain = (iterr) / (iterr+1) * prop_cov_chain + (c_draw - old_mean).reshape(-1, 1) @ (c_draw - mean_chain).reshape(1, -1) / (iterr+1)
        
            #prop_cov_chain = (iterr) / (iterr+1) * prop_cov_chain + c_draw.reshape(-1, 1)@c_draw.reshape(1, -1) / (iterr+1)
            

        if adaptive_RWMH == 1 and iterr == 0:

            #prop_cov_chain = c_draw[:, np.newaxis]@c_draw[np.newaxis,:]
            #old_mean = mean_chain.copy()
            #mean_chain = (iterr * mean_chain + c_draw) / (iterr + 1)
            prop_cov_chain = c_draw.reshape(-1, 1) @ c_draw.reshape(1, -1) 

        # Phase 2.3 Update MCMC chain, function chain, and current draw and value. 
            
        MCMCseq[:,iterr] = c_draw.flatten()

        # Rolling MCMC statistics

        SwitchesProp[iterr] = pswitch/(iterr+1)
        OutsideProp[iterr] = q/(iterr+1)

    # Compute final acceptance ratio
    AR = pswitch / maxdraw

    return MCMCseq, SwitchesProp, OutsideProp, AR                                     # Matrices that keep track of drawss outside LB and UB 


from scipy.stats import gaussian_kde


def BayesPost(fun, MCMC_seq, resample_size, central_tendency_opt, KDE):

    """ 
    Function for Bayesian analysis of the posterior distribution of functions g(Theta) of the estimand parameter vector Theta
    
        Inputs

            MCMC_seq                                 Obtained with MCMC procedure, must be long enough and convergent for ergodicity 
            resample_size                            Number of draws for resampling
            fun                                      Function with posterior distribution to be drawn from f(Theta)
                                                     Function must be scalar valued OR Boolean operator (for discrete hyptheses/logical statements)
            central_tendency_opt                        'mean' or 'median'
            KDE                                      Option for (Gaussian) Kernel Density Estimation (useful for plots etc)
                                                         inherits attributes/methods of gaussian_kde class from scipy.stats
        
        Outputs

            Function distribution (Df)(theta)
            Central Tendency measure (median/mode)
            Credible set around it (95pct CS)

    Note resample_size << maxdraw is fine if chain convergent and ergodicity satisfied

    """
    
    maxdraw = np.max([len(MCMC_seq),len(MCMC_seq.T)])                     # Pick largest dimension whatever the format of the MCMC
    draw_dim = np.min([len(MCMC_seq),len(MCMC_seq.T)])

    resample_chain = np.zeros((draw_dim, resample_size))                      # Random k x resample_size sample from MCMC
    ftheta_chain = np.zeros((1,resample_size))                                # Random sample from (Df)(theta)

    for resample_count in range(resample_size):
    
        index = np.random.random_integers(0,maxdraw)
        resample_chain[:,resample_count] = MCMC_seq[:,index]
    
    # Once chain is resampled, evalute function on sample to sample function distribution

    for iterr in range(resample_size):

        ftheta_chain[iterr] = fun(resample_chain(iterr))

    # Stats
    
    if central_tendency_opt == 'mean':                          # mean

        ct_ftheta = np.mean(ftheta_chain)

    elif central_tendency_opt == 'median':                      # median

        ct_ftheta = np.median(ftheta_chain)

    else: 

        print("defaulting to median for central tendency measure. Review choice if applicable.")
        ct_ftheta = np.median(ftheta_chain)                     # default to robust ct (median) if not specified

    # Two Sided 95% and 90% Credible Sets
        
    pct95low_ftheta = np.percentile(ftheta_chain, 2.50)
    pct95high_ftheta = np.percentile(ftheta_chain, 97.50)

    pct90low_ftheta = np.percentile(ftheta_chain, 5)
    pct90high_ftheta = np.percentile(ftheta_chain, 95)


    return ct_ftheta, pct95low_ftheta, pct95high_ftheta, pct90low_ftheta, pct90high_ftheta

def MCMC_rsample(MCMC_seq, resample_size, burnin):

    MCMC_seq = MCMC_seq[:, burnin+1:]                                      # discard set number of burn-in draws
    maxdraw = np.max([len(MCMC_seq),len(MCMC_seq.T)])                      # Pick largest dimension whatever the format of the MCMC
    draw_dim = np.min([len(MCMC_seq),len(MCMC_seq.T)])

    MCMC_sample = np.zeros((draw_dim, resample_size))                      # Pre-allocate random k x resample_size sample from MCMC

    for resample_count in range(resample_size):
    
        index = np.random.randint(0,maxdraw)
        MCMC_sample[:,resample_count] = MCMC_seq[:,index]
    
    return MCMC_sample

########## MCMC Sampler: Block-RWMH 

# Implements alternative sampler using probabilistic block partition and recursive conditional sampling,
# proven useful for high dimensional parameter spaces where efficiency of single block non-adaptive and adaptive samplers 
# is limited.

def BlockBayesMCMC(fun, theta0, maxdraw, bounds, epss, 
                   method, data, outputs_obs, 
                   dists, args1, args2, DSGE_mod, 
                   unknowns, targets, exogenous, 
                   Jk, Fk, modssin, T, exp_type, n_assets, compute_G, G):
    
    # NOT FINISHED TO CODE YET... working on it. 


    c_draw = theta0
    lpostdraw = -1e+200                                                # set it so that first draw is always accepted (Nimark style)
    epss = epss
    vscale = np.diag(np.abs(theta0))*epss + 0.00001*np.eye(len(theta0))
    vmean = np.zeros_like(theta0)

    # Preallocate storage
    MCMCseq = np.zeros((len(theta0),maxdraw))                              # MCMC draws sequence (n_params x n_draws)
    #FUNCseq = np.zeros((maxdraw,1))                                       # MCMC fun evals sequence

    OutsideProp=np.zeros((maxdraw,1))                                     # Matrices that keep track of drawss outside LB and UB 
    SwitchesProp=np.zeros((maxdraw,1))                                    # Matrices that keep track of switches (acceptances)

    if method == 'adaptive':
        adaptive_RWMH = 1
        prop_cov_chain = np.eye(len(theta0)) * epss                                     # Adaptive RWMH intialise cov matrix of proposal distribution
        mean_chain = theta0.copy()                                                      # Initialize mean for adaptive covariance

        #prop_cov_chain = theta0[:,np.newaxis]@theta0[np.newaxis, :]

    else:
        adaptive_RWMH = 0
        
    q=0                                                                   # Number of draws outside parameter boundaries
    pswitch=0                                                             # Number of switches (acceptances) for AR stats

    # Phase 2. Metropolis-Hastings Loop

    for iterr in range(maxdraw):

        # Draw new parameter vector from Gaussian kernel centred at old draw and compute posterior log-likelihood (note this includes log priors already)
        
        if adaptive_RWMH == 0:                                                           # non-adaptive RWMH
            newdraw = c_draw + np.random.multivariate_normal(vmean, vscale) 

        elif adaptive_RWMH == 1:
            if iterr > 0:
                
                # epss is c in usual notation

                vscale_adapt = epss * prop_cov_chain + 1e-8 * np.eye(len(theta0))         # Add small diagonal term for numerical stability

            else:
                
                vscale_adapt = vscale                                                     # Use initial scale for first iteration


            # Here we draw in (probabilistically assigned blocks, with 4 blocks)

            random.sample(range(len(theta0)), len(theta0))                               # generates a sequence/ordering





            newdraw = c_draw + np.random.multivariate_normal(vmean, vscale_adapt)         # adaptive RWMH

            if iterr == 0:
                print("Adaptive RWMH")

        # Impose bounds and Metropolis-compute step

        check1 = np.all(newdraw >= bounds.lb)                        
        check2 = np.all(newdraw <= bounds.ub)
        
        if check1 == 1:
            if check2 == 1:

                lpostnew = fun(newdraw, data, outputs_obs, dists, args1, args2, DSGE_mod, unknowns, targets, exogenous, Jk, Fk, modssin, T, exp_type, n_assets, compute_G, G)
                
                lpostnew = -1*lpostnew                             # LL_DSGE output is negative of LL for integration with np.minimise, here we need original
                
                # Compute log of asymmetrical gaussian kernels/prop distibution ratios, for robustness
                # q(theta(s-1) | theta(s)) / q(theta(s) | theta(s-1))

                # where with adaptive RWMH, q(theta(s) | theta(k)) = N(theta(k), epss*S(k)/(k+1))

                if adaptive_RWMH == 1 and iterr > 0:

                    newcov = (iterr) / (iterr+1) * prop_cov_chain + newdraw.reshape(-1, 1)@newdraw.reshape(1, -1) / (iterr+1)
            
                if adaptive_RWMH == 1 and iterr == 0:
                
                    newcov = c_draw[:, np.newaxis]@c_draw[np.newaxis,:]

                if iterr > 0:

                    lrat = np.log(mvnorm.pdf(c_draw, newdraw, epss * newcov + 1e-8 * np.eye(len(theta0))))-np.log(mvnorm.pdf(newdraw, c_draw, epss * prop_cov_chain + 1e-8 * np.eye(len(theta0))))
                
                if iterr == 0:                                      # first draw always accepted

                    lrat = 0

                # Log- Metropolis Statistic

                laccprob = lpostnew - lpostdraw + lrat     

                #laccprob = lpostnew - lpostdraw

            else:

                q = q + 1                                           # Update count of bound violations
                laccprob = -1e+200                           # Set acceptance probability low enough to reject draw a.s. 

        else:
            q = q + 1                                           # Update count of bound violations
            laccprob = -1e+200                           # Set acceptance probability low enough to reject draw a.s.        

            
        # Probabilistic A-R
            
        if np.log(np.random.uniform(0,1)) <= laccprob:
            c_draw = 1*newdraw
            lpostdraw = 1*lpostnew
            pswitch = pswitch + 1
            #print("Accept")
            
        else:
            c_draw = 1*c_draw 
            lpostdraw = 1*lpostdraw
            #print("Reject")

        if adaptive_RWMH == 1 and iterr > 0:

            # Update running mean
            old_mean = mean_chain.copy()
            mean_chain = (iterr * mean_chain + c_draw) / (iterr + 1)
            
            # Update covariance using Welford's online algorithm

            # prop_cov_chain = (iterr - 1) / iterr * prop_cov_chain + (c_draw - old_mean).reshape(-1, 1) @ (c_draw - mean_chain).reshape(1, -1) / iterr
            
            # Using Nimark's version without recrusive mean of MCMC

            #prop_cov_chain = (iterr) / (iterr+1) * prop_cov_chain + (c_draw - old_mean).reshape(-1, 1) @ (c_draw - mean_chain).reshape(1, -1) / (iterr+1)
        
            prop_cov_chain = (iterr) / (iterr+1) * prop_cov_chain + c_draw.reshape(-1, 1)@c_draw.reshape(1, -1) / (iterr+1)
            

        if adaptive_RWMH == 1 and iterr == 0:

            prop_cov_chain = c_draw[:, np.newaxis]@c_draw[np.newaxis,:]

        # Phase 2.3 Update MCMC chain, function chain, and current draw and value. 
            
        MCMCseq[:,iterr] = c_draw.flatten()

        # Rolling MCMC statistics

        SwitchesProp[iterr] = pswitch/(iterr+1)
        OutsideProp[iterr] = q/(iterr+1)

    # Compute final acceptance ratio
    AR = pswitch / maxdraw

    return MCMCseq, SwitchesProp, OutsideProp, AR

########## NUMERICAL/LOSS-MINIMISATION BASED HISTORICAL BUSINESS CYCLE DECOMPOSITION

def bcycle_simul(eps, vars, data_series, Gmatrix, shock_params, modss):
    
    """ Function to compute loss function between model simulation at candidate historical shock series and real aggregate series.
        This is conditional on the estimated parameters via the gen.eq. Jacobian G (dynamic parameters), and the estimated shock parameters.
        Because it is conditional on uncertain parameters, in principle this function and its minimiser (a sequence of vector innovations), 
        also has a posterior distribution. The current implementation supports the seven Smets & Wouters (2007) shocks.

        Inputs:
            - epsilons                      Candidate draw of Shock Series T x N
            - var_name                      Name of variable (assumed accessible through Jacobian) as a dict. 'name'
            - data_series                          Univariate series to fit (linearly detrended so that in dev. from stst)
            - G                             Gen. Eq. Jacobian 
            - shock_params                  Estimated or calibrated parameters of aggregate shocks blocks, a-la-Smets & Wouters

        Output:
            - L                             Loss (conditional on parameters) for minimisation
    """

    #output_obs=['Y', 'C', 'Inv', 'hours', 'w', 'i', 'pi']

    L = copy.deepcopy(data_series)
    A = copy.deepcopy(data_series)
    S = copy.deepcopy(data_series)

    hor = len(data_series)

    # Unpack sequence of vector innovations and construct shocks series
    # sequences are in terms of standard deviations in the shock
    epsilons = np.reshape(eps, shape=(hor, 7))
    eps_C  = 1*epsilons[:,0]
    eps_r  = 1*epsilons[:,1]
    eps_z  = 1*epsilons[:,2]
    eps_g  = 1*epsilons[:,3]
    eps_rp = 1*epsilons[:,4]
    eps_p  = 1*epsilons[:,5]
    eps_w  = 1*epsilons[:,6]

    # conformable dimension + period 0 shock
    eta_CC = eps_C
    eta_rr = eps_r
    eta_gg = eps_g
    eta_zz = eps_z
    eta_rpp = eps_rp
    eta_pp = eps_p
    eta_ww = eps_w

    # other periods ...T, recursive/filter + innovation

    for tt in range(1,hor):
        eta_CC[tt] = shock_params[0]*eta_CC[tt-1] + eps_C[tt]
        eta_rr[tt] = shock_params[1]*eta_rr[tt-1] + eps_r[tt]
        eta_zz[tt] = shock_params[2]*eta_zz[tt-1] + eps_z[tt]
        eta_gg[tt] = shock_params[3]*eta_gg[tt-1] + eps_g[tt]
        eta_rpp[tt] = shock_params[4]*eta_rpp[tt-1] + eps_rp[tt]
        eta_pp[tt] = shock_params[5]*eta_pp[tt-1] + eps_p[tt] - shock_params[14]*eps_p[tt-1]
        eta_ww[tt] = shock_params[6]*eta_ww[tt-1] + eps_w[tt] - shock_params[15]*eps_w[tt-1]

    # Compute Simulation (S | theta, dynparams)

    # At a 1st order perturbation in the sequence space, linearly additive in shocks. Truncated after end of series (i.e. shocks = 0).

    # Smets-Wouters Components (tracked) and Aggregate Path(s)
    
    k = 0 

    for var_name in vars:

        # simulation and normalisation

        if var_name in['i','pi']:

            CC  = Gmatrix[var_name]['eps_C']@eta_CC
            Cr  = Gmatrix[var_name]['eps_r']@eta_rr
            Cz  = Gmatrix[var_name]['eps_z']@eta_zz
            Cg  = Gmatrix[var_name]['eps_g']@eta_gg
            Crp = Gmatrix[var_name]['eps_rp']@eta_rpp
            Cp  = Gmatrix[var_name]['eps_p']@eta_pp
            Cw  = Gmatrix[var_name]['eps_w']@eta_ww

        else: 

            CC  = Gmatrix[var_name]['eps_C']@eta_CC/modss[var_name]
            Cr  = Gmatrix[var_name]['eps_r']@eta_rr/modss[var_name]
            Cz  = Gmatrix[var_name]['eps_z']@eta_zz/modss[var_name]
            Cg  = Gmatrix[var_name]['eps_g']@eta_gg/modss[var_name]
            Crp = Gmatrix[var_name]['eps_rp']@eta_rpp/modss[var_name]
            Cp  = Gmatrix[var_name]['eps_p']@eta_pp/modss[var_name]
            Cw  = Gmatrix[var_name]['eps_w']@eta_ww/modss[var_name]

        # save what needed

        S[:, k] = (CC + Cr + Cz + Cg + Crp + Cp + Cw)*100           # Simulation | eps, theta
        L[:, k] = S[:, k] - A[:, k]                         # Loss | eps, theta, data
        k = k+1

    k = 0

    # Compute Quadratic Prediction Loss (SSR) - SSR norm

    r = L.flatten(order='F')[np.newaxis,:]@L.flatten(order='F')[:,np.newaxis]


    # ....
    #r = np.max(np.abs(S - A))                               # using sup norm, minimising the largest residual in absolute value

    #r = np.sum(r**2)

    # r = (S - A)
    #print(r), #CC, Cr, Cz, Cg, Crp, Cp, Cw

    #print(r)

    return r, S

def bcycle_loss(eps, var_name, data_series, Gmatrix, shock_params, modss, fun = bcycle_simul):

    r_draw, S_draw = fun(eps, var_name, data_series, Gmatrix, shock_params, modss)

    # , CC, Cr, Cz, Cg, Crp, Cp, Cw

    return r_draw


#######################
## function to plot shocks
##########


def plot_shocks_history(eps_hat_est, shock_vars, dt_dates, ncols=3, figsize=(14, 10), shock_labels=None):
    """
    Plot historical series of each shock in eps_hat_est as separate bar charts with a final legend subplot.

    Parameters:
    - eps_hat_est: numpy.ndarray of shape (Tobs, n_shocks)
    - shock_vars: list of str, names for each shock (length n_shocks)
    - dt_dates: array-like of datetime-like values of length Tobs for x-axis
    - ncols: int, max number of subplots per row
    - figsize: tuple, overall figure size
    - shock_labels: list of str, optional. Labels for legend. If None, uses shock_vars.

    Returns:
    - fig: matplotlib.figure.Figure
    """
    n_shocks = len(shock_vars)
    Tobs = eps_hat_est.shape[0]
    total_subplots = n_shocks + 1  # +1 for legend
    ncols = max(1, min(ncols, total_subplots))
    nrows = (total_subplots + ncols - 1) // ncols  # ceiling

    # Numeric x positions for bars
    x = np.arange(Tobs)

    # Prepare tick labels (downsample for readability)
    tick_step = max(1, Tobs // 8)
    try:
        dt_fmt = pd.to_datetime(dt_dates)
        tick_labels = [d.strftime('%Y-%m') for d in dt_fmt[::tick_step]]
    except Exception:
        tick_labels = [str(d) for d in dt_dates[::tick_step]]

    # Use shock_labels if provided, else default to shock_vars
    if shock_labels is None:
        shock_labels = shock_vars

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes = np.atleast_1d(axes).flatten()

    # Plot each shock in its own subplot
    for i, name in enumerate(shock_vars):
        ax = axes[i]
        ax.bar(x, eps_hat_est[:, i], width=0.8, color=f"C{i}")
        ax.set_title(name)
        ax.grid(True, alpha=0.3)
        ax.set_xticks(x[::tick_step])
        ax.set_xticklabels(tick_labels, rotation=45, fontsize=8)

    # Legend in last subplot
    legend_ax = axes[total_subplots - 1]
    legend_ax.axis('off')
    handles = [plt.Line2D([0], [0], color=f"C{i}", linewidth=2) for i in range(n_shocks)]
    legend_ax.legend(handles, shock_labels, loc='center', framealpha=1)

    # Hide any remaining unused subplots
    for j in range(total_subplots, len(axes)):
        axes[j].set_visible(False)

    plt.tight_layout()


######################################################################################################
## Charts
######################################################################################################

def mjmh_bc_irfs(theta,ss, G,shocks,output,normss=True):
    
    '''
    Function to compute IRFs under MJMH sticky expectations for given parameters
    theta: array of parameters [rho_C, rho_rp, rho_z, rho_r, rho_g, rho_p, rho_w, sd_C, sd_rp, sd_z, sd_r, sd_g, sd_p, sd_w, ma_rp, ma_r]
    ss: steady state dictionary
    G: GE jacobian
    output: variable to plot IRFs for ('Y' or 'i')

    '''

    rhos=theta[0:7]
    sds=theta[7:14]
    ma=np.zeros((7,))
    ma[5:7]=theta[14:16]

    T=G['Y']['eps_r'].shape[0]

    irfs_bc=np.zeros((T,7))

    fig_irf,ax = plt.subplots(1,7,figsize=(4*6,4))
    
    ii=0
    
    for i in shocks:

        eps=np.zeros((T,))
        eps[0]=sds[ii]
        eps[1]=rhos[ii]*eps[0] - ma[ii]*eps[0]
        eps[2:T]=np.power(rhos[ii],np.arange(1,T-1))*eps[1]

        if normss:
            irfs_bc[:,ii]=G[output][i]@eps/ss[output]
        else: 
            irfs_bc[:,ii]=G[output][i]@eps
        
        ax[ii].plot(irfs_bc[:,ii],label='Rational E.')
        ax[ii].set_xlim(0,25)
        ax[ii].set_title(f'IRF to 1sd {i} shock')
        ax[ii].axhline(0, color='black',linewidth=0.5)

        ii=ii+1

    return fig_irf

def mjmh_bc_irfs_forc(theta,ss, G,shocks):
    
    '''
    Function to compute IRFs under MJMH sticky expectations for given parameters
    theta: array of parameters [rho_C, rho_rp, rho_z, rho_r, rho_g, rho_p, rho_w, sd_C, sd_rp, sd_z, sd_r, sd_g, sd_p, sd_w, ma_rp, ma_r]
    ss: steady state dictionary
    G: GE jacobian
    output: variable to plot IRFs for ('Y' or 'i')

    '''

    rhos=theta[0:7]
    sds=theta[7:14]
    ma=np.zeros((7,))
    ma[5:7]=theta[14:16]

    T=G['Y']['eps_r'].shape[0]

    irfs_bc=np.zeros((T,7))
    irfs_forc1=np.zeros((T,7))
    irfs_forc2=np.zeros((T,7))

    fig_irf,ax = plt.subplots(1,7,figsize=(4*6,4))
    
    ii=0
    
    for i in shocks:

        eps=np.zeros((T,))
        eps[0]=sds[ii]
        eps[1]=rhos[ii]*eps[0] - ma[ii]*eps[0]
        eps[2:T]=np.power(rhos[ii],np.arange(1,T-1))*eps[1]

        irfs_bc[:,ii]=G['pi'][i]@eps
        irfs_bc[:,ii]=np.concatenate([irfs_bc[:-4,ii]+irfs_bc[1:-3,ii]+irfs_bc[2:-2,ii]+irfs_bc[3:-1,ii],np.zeros((4,))]) # convert to quarterly
        irfs_forc1[:,ii]=(G['CPIMICH'][i]@eps)
        irfs_forc2[:,ii]=(G['CPISPF'][i]@eps)

        ax[ii].plot(irfs_bc[:,ii],label='Actual')
        ax[ii].plot(irfs_forc1[:,ii],label='HH forc')
        ax[ii].plot(irfs_forc2[:,ii],label='Prof forc')
        ax[ii].set_xlim(0,25)
        ax[ii].set_title(f'IRF to 1sd {i} shock')
        ax[ii].axhline(0, color='black',linewidth=0.5)

        if ii==0:
            ax[ii].legend()
        ii=ii+1

    return fig_irf

####### Sequence-Space Taylor Expansion and MA-based Simulation #####################

def get_M(Tsim, G, varname, trunc = 1000):

    ''' Return expanded version of the matrix pre-multiplying shock history (with pre-history of shocks)
     where G is the SSJ matrix containing the terms in a first-order Taylor expansion around the det. steady state.
     As standard the pre-history length is set to the perturbation/IRF horizon so that in period 0 response is accumulated from
     current innovation plus ones accrued through to T_irf-1. 
    '''

    # get shock labels from G dict with list comp.

    shock_labs = [k for k in G[varname]]                  

    T_irf = min(len(G[varname][shock_labs[0]]), trunc)

    # Expanded/companion matrix for seq. space simulation (unanticipating process) stored as dict

    G_expand = {shock_id : np.zeros((Tsim, Tsim + T_irf - 1)) for shock_id in shock_labs}   

    for shock_id in G_expand:
        for tt in range(Tsim):

            G_expand[shock_id][tt, tt:tt+T_irf] = np.flip(G[varname][shock_id][:,0])
            
    return G_expand

def simulate_SSJ(G, ss0, eps_hist, varname, shock_order=[0,1,2,3,4,5,6], T_cut=0, return_G_expand = True):
    '''Simulate from shocks series with pre-history using companion/expanded Taylor expansion matrix G_expand in the innovations
    history'''

    ####  Back out companion MA matrix with Taylor series expansion in the innovations history {e_{-T_irf - T_sim + 1} ... e_{T_sim -1}}
    # ### from SSJ 

    shock_labs = [s for s in G[varname]] 
    T_sim = len(eps_hist)
    T_irf = len(G[varname][shock_labs[0]])

    eps_transposed = eps_hist
    eps_hist = eps_hist.T

    G_expand = get_M(Tsim = T_sim, G=G, varname=varname)

                                 # get shocks
    #T_irf = len(G_expand[shock_labs[0]].T)

    x = np.zeros(T_sim+1)

    eps_expand = {s : np.zeros(T_irf + T_sim - 1) for s in shock_labs}


    for s in range(len(shock_labs)):

        if s <= 6:
            eps_expand[shock_labs[s]][T_irf - 1:] = eps_transposed[:,shock_order[s]]

    for s in range(len(shock_labs)):
        if s <= 6:  

            sigma_here = ss0['sigma_' + shock_labs[s][4:]]           # 'eps_C' -> 'sigma_C'

            for t in range(1,T_sim):
               
                x[t-1] += G_expand[shock_labs[s]][t-1]@eps_expand[shock_labs[s]]*sigma_here
 

    if return_G_expand:
        return x[T_cut:], G_expand
    else:
        return x[T_cut:]
    
# Ergodic moments

# ...
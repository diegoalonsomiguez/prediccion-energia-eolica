import statsmodels.api as sm
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error


"""
SARIMAX_TRAIN
This function fit a SARIMAX model with the specified hyperparameters. 
If a period is given, it will make the TS stacionary via the differentiation method.

Parameters
----------
s : array_like
    The complete temporal series (joined in one array or dataframe training, 
    validation and test sets).

order : iterable or iterable of iterables
        The (p,d,q) order of the model for the number of AR parameters, differences, 
        and MA parameters.

n_tr : integer
       The size of the training to be considered.
        
period : integer
         Period to compute the differentiated series.

seasonal_order : iterable, optional
                 The (P,D,Q,s) order of the seasonal component of the model for 
                 the AR parameters, differences, MA parameters, and periodicity.
                 
exog: array_like, optional
      The exogenous series (joined in one array or dataframe training, 
    validation and test sets).
"""

def SARIMAX_train(s, order, n_tr, period=0, seasonal_order=(0,0,0,0), exog=None):
    s_aux = s.copy()
    if (period != 0):
        s_aux = s_aux.diff(periods=period)
    
    if exog is None:
        exogTrain = None
    else:
        exogTrain = exog[:n_tr].to_numpy()
        
    tr_mod = sm.tsa.SARIMAX(s_aux[:n_tr].to_numpy(), exog=exogTrain, 
                            order=order, seasonal_order=seasonal_order)
    #The parameter values are estimated using just the training data
    tr_res = tr_mod.fit()

    #Extend the parameters to the whole series
    if exog is None:
        exogExtend = None
    else:
        exogExtend = exog.to_numpy()
        
    res = tr_res.extend(s_aux.to_numpy(), exog=exogExtend)
    
    return res

"""
SARIMAX_PREDICT
This function predict using a SARIMAX model previously defined.

Parameters
----------
model : previous trained model

s : array_like
    The complete temporal series (joined in one array or dataframe trainning, 
    validation and test sets).

start : integer
        Index where to start predicting.

end : integer
       Index where to end the prediction.
        
horizon : integer
          Horizon for the prediction (0 by default).

period : integer
         Period to de-compute the differentiated series (0 by default). 
"""

def SARIMAX_predict(model, s, start, end, horizon=0, period=0):
    if horizon == 0:
        pred = model.predict(start=start, end=end - 1, dynamic=False)
    else:
        pred = []
        for i in range(start, end):
            print('\r\tComputing... (%5d / %5d)' % (i, end), end='')
            pred.append(model.predict(start=i-horizon, end=i, dynamic=True)[horizon])
        pred = np.array(pred)
        print('\r%50s\r' % ' ', end='')
    if (period != 0):
        return pred + s[start - period:end - period].to_numpy()
    else:
        return pred
    
"""
ERRORS_BY_HOUR
This function computes the errors (MAE or MSE), first for the whole test dataset, 
and then per hour separetely.

Parameters
----------
true : array_like
    The real temporal series during a particular testing period. 

pred : array_like
    The predicted temporal series during a particular testing period. 

MAE : boolean, True by default
      True for computing mean_absolute_error, False for computing mean_squared_error

"""
def errors_by_hour(true, pred, MAE=True):
    ind = true.index
    ind_hour = ind.hour
    min_hour = ind_hour.min()
    max_hour = ind_hour.max()
    
    if MAE==True:
        maes = [mean_absolute_error(true, pred)]
        for hour in range(min_hour, max_hour + 1):
            maes.append(mean_absolute_error(true[ind_hour == hour].to_numpy(), 
                                            pred[ind_hour == hour]))
        return np.arange(min_hour, max_hour + 1), maes
    else: 
        mses = [mean_squared_error(true, pred)]
        for hour in range(min_hour, max_hour + 1):
            mses.append(mean_squared_error(true[ind_hour == hour].to_numpy(), 
                                           pred[ind_hour == hour]))
        return np.arange(min_hour, max_hour + 1), mses
    
"""
SARIMAX_VALIDATE
It obtains the optimal hyperparameters, based on the MAE as score function

Parameters
----------
horizon : integer
          Horizon for the prediction.

s : array_like
    The complete temporal series (joined in one array or dataframe trainning, 
    validation and test sets).

n_tr : integer
       The size of the training set to be considered.

n_va : integer
       The size of the validation set to be considered.

period : integer
         Period to de-compute the differentiated series (0 by default). 
"""
def SARIMAX_validate(horizon, s, n_tr, n_va, period=0):
    vec_p = np.arange(10)
    vec_q = np.arange(10)
    
    best_e = np.inf
    
    true = s[n_tr:n_tr + n_va].to_numpy()
    for p in vec_p:
        for q in vec_q:
            try:
                model = SARIMAX_train(s, (p, 0, q), n_tr, period=period)
                pred = SARIMAX_predict(model, s, n_tr, n_tr + n_va, horizon, period=period)
                e = mean_absolute_error(true, pred)
            except Exception as exc:
                e = np.inf
            if (e < best_e):
                best_e = e
                best_p = p
                best_q = q
            
            print('%d %d => %.4f' % (p, q, e))
    
    order = (best_p, 0, best_q)
    print('\tBest:', order)

    return order

"""
SARIMA_VALIDATE_SEASONAL
It obtains the optimal sesonal hyperparameters, based on the MAE as score function

Parameters
----------
horizon : integer
          Horizon for the prediction.

s : array_like
    The complete temporal series (joined in one array or dataframe trainning, 
    validation and test sets).

n_tr : integer
       The size of the training set to be considered.

n_va : integer
       The size of the validation set to be considered.

p : integer
    AR order.
    
p : integer
    MA order.
    
d : integer
    differentiating order for ARIMA.
    
per: integer
     period for seasonbal evaluation.
"""
def SARIMA_validate_seasonal(horizon, s, n_tr, n_va, p, d, q, per):
    vec_P = np.arange(3)
    vec_Q = np.arange(2)
    vec_D = np.arange(2)
    
    best_e = np.inf
    
    true = s[n_tr:n_tr + n_va].to_numpy()
    for P in vec_P:
        for Q in vec_Q:
            for D in vec_D:
                try:
                    print("TRAIN %d %d % d" % (P, D, Q))
                    model = SARIMAX_train(s, (p, d, q), n_tr, period=0, seasonal_order=(P,D,Q,per))
                    print("PRED")
                    pred = SARIMAX_predict(model, s, n_tr, n_tr + n_va, horizon, period=0)
                    e = mean_absolute_error(true, pred)
                except Exception as exc:
                    e = np.inf
                if (e < best_e):
                    best_e = e
                    best_P = P
                    best_Q = Q
                    best_D = D
            
                print('%d %d % d => %.4f' % (P, D, Q, e))
    
    seasonal_order = (best_P, best_D, best_Q, per)
    print('\tBest:', seasonal_order)

    return seasonal_order
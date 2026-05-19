import jax
import jax.numpy as jnp

def make_h0(coeffs,phi_functions):#coeffs[0] is just the average
    def h0(X):
        phis = phi_functions(X)
        return jnp.einsum("bi,i->b",phis,coeffs[1:])+coeffs[0]
    return h0

def sample_normal_noise(key,Z,X,h0c,var,true_cm):
    if isinstance(var,float):
        var = lambda z, r=var : r #ensure callale
    sigmas = jax.vmap(var)(Z).ravel()
    keys = jax.random.split(key,Z.shape[0])
    V = jax.vmap(lambda k,v : jax.random.normal(k)*(v**.5),in_axes=(0,0))(keys,sigmas)
    
    umz = jnp.concat([jnp.ones((Z.shape[0],1)),true_cm.mu(Z)],axis=-1)
    vpx = jnp.concat([jnp.ones((Z.shape[0],1)),true_cm.phi(X)],axis=-1)
    h0X = jnp.einsum("i,bi->b",h0c,vpx)
    joint_svs = jnp.concatenate([jnp.ones(1,),true_cm.singular_values])
    joint_feature_squared_norms = jnp.concatenate([jnp.ones(1,),true_cm.FX2_avg])
    Th0Z = jnp.einsum("i,i,i,bi->b",joint_feature_squared_norms,h0c,joint_svs,umz)

    eps = Th0Z-h0X+V
    Y = eps + h0X
    return Y.reshape((-1,1)),eps,h0X

def min_eval(A):
    evals = jnp.linalg.eigh(A)[0]
    return evals[0]

def stage_one(Z,X,mu,phi,eta = 0.0, adaptive = False, reg_factor = 1.0): # minimising \|phi(X)-A\mu(Z)\|^2
    assert Z.shape[0]==X.shape[0]
    b=Z.shape[0]
    FZ = mu(Z)
    FX = phi(X)

    cov_XZ = jnp.einsum("bi,bj->ij",FX,FZ) / b
    cov_Z = jnp.einsum("bi,bj->ij",FZ,FZ) / b

    if adaptive:
        emin = min_eval(cov_Z)
        reg = emin*reg_factor
    else:
        reg =eta

    A_hat = cov_XZ @ jnp.linalg.pinv(cov_Z + reg*jnp.eye(cov_Z.shape[0]))
    return A_hat

def stage_two(Z,Y,A,mu,eta = 0.0, adaptive = False, reg_factor = 1.0): # minimising \|Y- beta * A mu(Z)\|^2
    assert Z.shape[0]==Y.shape[0]
    b=Z.shape[0]
    FXhat = jnp.einsum("ij,bj->bi",A, mu(Z))

    cov_YFXhat =  jnp.einsum("bi,bj->ij",Y,FXhat) / b
    cov_FXhat= jnp.einsum("bi,bj->ij",FXhat,FXhat) / b

    if adaptive:
        emin = min_eval(cov_FXhat)
        reg = emin*reg_factor
    else:
        reg = eta
    beta_hat = cov_YFXhat @ jnp.linalg.pinv(cov_FXhat + reg*jnp.eye(cov_FXhat.shape[0]))

    return beta_hat.flatten()

def tsls(Z1,X1,Z2,Y2,mu,phi,eta1=0.0,eta2=0.0, adaptive = False, reg_factor = 1.0): #sieve 2SLS estimator
    assert Z1.shape[0]==X1.shape[0] and Z2.shape[0]==Y2.shape[0]
    Ahat = stage_one(Z1,X1,mu,phi,eta=eta1,adaptive=adaptive,reg_factor=reg_factor)
    return stage_two(Z2,Y2,Ahat,mu,eta=eta2,adaptive=adaptive,reg_factor=reg_factor)


def feature_projection(phi,X,fX): #better oracle would be a regression based on true conditional expectation
    FX = phi(X)
    v_oracle,_,_,_ = jnp.linalg.lstsq(FX,fX)
    return v_oracle

def a_opt(mu,Z,Y,gamma=0.0001, adaptive = False, reg_factor = 1.0):
    assert Z.shape[0]==Y.shape[0]
    b=Z.shape[0]
    FZ = mu(Z)
    cov_Z=jnp.einsum("bi,bj->ij",FZ,FZ)/b
    if adaptive:
        emin = min_eval(cov_Z)
        reg = emin*reg_factor
    else:
        reg =gamma 
    cov_ZY = jnp.einsum("bi,b...->i",FZ,Y)/b
    cov_Z_inv = jnp.linalg.pinv(cov_Z+reg*jnp.eye(FZ.shape[1]))
    ahat = cov_Z_inv@cov_ZY
    return ahat

def iv_new(phi,linear,X,a,gamma=0.0001, adaptive=False, reg_factor=1.0):
    FX=phi(X)
    FX=jnp.einsum("ij,bj->bi",linear.l().T,FX)
    b=X.shape[0]
    cov_X = jnp.einsum("bi,bj->ij",FX,FX)/b
    if adaptive:
        emin = min_eval(cov_X)
        reg = emin*reg_factor
    else:
        reg =gamma
    cov_X_inv = jnp.linalg.pinv(cov_X+reg*jnp.eye(FX.shape[1]))
    bhat = cov_X_inv @ a
    return bhat

def iv_new_new(mu,phi,linear,Z,X,Y,gamma=0.0001):
    assert Z.shape[0]==X.shape[0] and Z.shape[0]==Y.shape[0]
    b=Z.shape[0]
    FX = jnp.einsum("ij,bj->bi",linear.l().T,phi(X))
    FZ = mu(Z)
    cov_ZX = jnp.einsum("bi,bj->ij",FZ,FX)/b
    cov_ZY = jnp.einsum("bj,bk->j",FZ,Y)/b
    
    bhat = jnp.linalg.pinv(cov_ZX+gamma*jnp.eye(FX.shape[1]))@cov_ZY
    return bhat

def cv_stage1(Z,X,mu,phi,etas,n_splits=5,key=jax.random.key(0)):
    b = Z.shape[0]
    assert b == X.shape[0], "Z and X must have the same number of samples."

    # Create indices for k-fold split
    indices = jax.random.permutation(key, b)
    fold_indices = jnp.array_split(indices, n_splits)

    def get_cv_error_for_eta(eta):
        """Calculates the average cross-validation error for a single eta."""
        total_error = 0.0
        for i in range(n_splits):
            # Select training and testing folds
            test_idx = fold_indices[i]
            train_idx = jnp.concatenate([fold_indices[j] for j in range(n_splits) if i != j])

            Z_train, X_train = Z[train_idx], X[train_idx]
            Z_test, X_test = Z[test_idx], X[test_idx]

            # Train on the training fold
            A_hat = stage_one(Z_train, X_train, mu, phi, eta=eta, adaptive=False)

            # Evaluate on the testing fold
            FX_test = phi(X_test)
            FZ_test = mu(Z_test)
            FX_hat_test = jnp.einsum("ij,bj->bi", A_hat, FZ_test)
            
            error = jnp.average((FX_test - FX_hat_test)**2)
            total_error += error
        
        return total_error / n_splits

    # Use vmap to efficiently compute errors for all etas
    cv_errors = jax.vmap(get_cv_error_for_eta)(etas)

    # Find the eta that minimizes the cross-validation error
    best_eta_idx = jnp.argmin(cv_errors)
    best_eta = etas[best_eta_idx]

    return best_eta, cv_errors


def cv_stage2(Z,Y,Ahat,mu,phi,etas,n_splits=5,key=jax.random.key(0)):
    b = Z.shape[0]
    assert b == Y.shape[0], "Z and X must have the same number of samples."

    # Create indices for k-fold split
    indices = jax.random.permutation(key, b)
    fold_indices = jnp.array_split(indices, n_splits)

    def get_cv_error_for_eta(eta):
        """Calculates the average cross-validation error for a single eta."""
        total_error = 0.0
        for i in range(n_splits):
            # Select training and testing folds
            test_idx = fold_indices[i]
            train_idx = jnp.concatenate([fold_indices[j] for j in range(n_splits) if i != j])

            Z_train, Y_train = Z[train_idx], Y[train_idx]
            Z_test, Y_test = Z[test_idx], Y[test_idx]

            # Train on the training fold
            bhat = stage_two(Z_train,Y_train,Ahat, mu, eta=eta, adaptive=False)

            # Evaluate on the testing fold in the same predicted X-feature
            # space that stage_two fits on.
            FZ_test = mu(Z_test)
            FXhat_test = jnp.einsum("ij,bj->bi", Ahat, FZ_test)
            Y_hat_test = jnp.einsum("j,bj->b", bhat, FXhat_test)
            
            error = jnp.average((Y_test.flatten() - Y_hat_test)**2)
            total_error += error
        
        return total_error / n_splits

    # Use vmap to efficiently compute errors for all etas
    cv_errors = jax.vmap(get_cv_error_for_eta)(etas)

    # Find the eta that minimizes the cross-validation error
    best_eta_idx = jnp.argmin(cv_errors)
    best_eta = etas[best_eta_idx]

    return best_eta, cv_errors

def cv_tsls(Z, X, Y, mu, phi, etas1, etas2, n_splits=5, key=jax.random.key(0)):
    """
    Performs k-fold cross-validation to select the best regularization parameters
    'eta1' and 'eta2' for the tsls estimator via a grid search over the full
    two-stage criterion.

    Args:
        Z (jax.Array): Instrumental variables data.
        X (jax.Array): Treatment variables data.
        Y (jax.Array): Outcome data.
        mu (callable): Feature function for Z.
        phi (callable): Feature function for X.
        etas1 (jax.Array): An array of eta1 values to test (1st stage reg).
        etas2 (jax.Array): An array of eta2 values to test (2nd stage reg).
        n_splits (int): The number of folds to use for cross-validation.
        key (jax.random.KeyArray): JAX random key for creating the folds.

    Returns:
        tuple[float, float, jax.Array]: A tuple containing the best eta1, best eta2,
                                        and a 2D array of the cross-validation
                                        errors for each pair.
    """
    if isinstance(etas1,float):
        etas1 = jnp.array(etas1).reshape((1,))
        
    if isinstance(etas2,float):
        etas2 = jnp.array(etas2).reshape((1,))
    b = Z.shape[0]
    assert b == X.shape[0] and b == Y.shape[0], "Z, X, and Y must have the same number of samples."

    # Create indices for k-fold split
    indices = jax.random.permutation(key, b)
    fold_indices = jnp.array_split(indices, n_splits)

    def get_cv_error_for_eta(eta1, eta2):
        """Calculates the average cross-validation error for a single (eta1, eta2) pair."""
        total_error = 0.0
        for i in range(n_splits):
            # Select training and testing folds
            test_idx = fold_indices[i]
            train_idx = jnp.concatenate([fold_indices[j] for j in range(n_splits) if i != j])

            Z_train, X_train, Y_train = Z[train_idx], X[train_idx], Y[train_idx]
            Z_test, Y_test = Z[test_idx], Y[test_idx]

            # Train both 2SLS stages on the training fold.
            A_hat = stage_one(Z_train, X_train, mu, phi, eta=eta1, adaptive=False)
            beta_hat = stage_two(Z_train, Y_train, A_hat, mu, eta=eta2, adaptive=False)

            # Evaluate in the IV-predicted second-stage feature space.
            FZ_test = mu(Z_test)
            FX_hat_test = jnp.einsum("ij,bj->bi", A_hat, FZ_test)
            Y_pred = jnp.einsum("i,bi->b", beta_hat, FX_hat_test)
            
            error = jnp.average((Y_test.flatten() - Y_pred)**2)
            total_error += error
        
        return total_error / n_splits

    # Use nested vmap to efficiently compute errors for the entire grid of etas
    cv_errors = jax.vmap(jax.vmap(get_cv_error_for_eta, in_axes=(None, 0)), in_axes=(0, None))(etas1, etas2)

    # Find the 2D index of the minimum error in the grid
    best_eta_idx_flat = jnp.argmin(cv_errors)
    best_eta_idx_1, best_eta_idx_2 = jnp.unravel_index(best_eta_idx_flat, cv_errors.shape)

    # Select the best eta values using the 2D index
    best_eta1 = etas1[best_eta_idx_1]
    best_eta2 = etas2[best_eta_idx_2]
    
    return best_eta1, best_eta2, cv_errors


def _as_eta_grid(etas):
    return jnp.sort(jnp.asarray(etas).reshape((-1,)))


def _stage_one_features(FZ, FX, eta):
    b = FZ.shape[0]
    cov_XZ = jnp.einsum("bi,bj->ij", FX, FZ) / b
    cov_Z = jnp.einsum("bi,bj->ij", FZ, FZ) / b
    return cov_XZ @ jnp.linalg.pinv(cov_Z + eta * jnp.eye(cov_Z.shape[0], dtype=cov_Z.dtype))


def _stage_two_features(FZ, Y, A, eta):
    b = FZ.shape[0]
    Y = Y.reshape((-1,))
    FXhat = jnp.einsum("ij,bj->bi", A, FZ)
    cov_YFXhat = jnp.einsum("b,bj->j", Y, FXhat) / b
    cov_FXhat = jnp.einsum("bi,bj->ij", FXhat, FXhat) / b
    return cov_YFXhat @ jnp.linalg.pinv(cov_FXhat + eta * jnp.eye(cov_FXhat.shape[0], dtype=cov_FXhat.dtype))


def _tsls_features(FZ, FX, Y, eta1, eta2):
    Ahat = _stage_one_features(FZ, FX, eta1)
    return _stage_two_features(FZ, Y, Ahat, eta2)


def _make_cv_feature_splits(FZ, FX, Y, n_splits, key):
    b = FZ.shape[0]
    if b != FX.shape[0] or b != Y.shape[0]:
        raise ValueError("FZ, FX, and Y must have the same number of samples.")
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2.")
    usable = (b // n_splits) * n_splits
    if usable == 0:
        raise ValueError(f"n_splits={n_splits} is too large for {b} samples.")

    indices = jax.random.permutation(key, b)[:usable]
    fold_indices = indices.reshape((n_splits, usable // n_splits))
    train_FZ, train_FX, train_Y, test_FZ, test_FX, test_Y = [], [], [], [], [], []
    for fold in range(n_splits):
        test_idx = fold_indices[fold]
        train_idx = jnp.concatenate([fold_indices[i] for i in range(n_splits) if i != fold])
        train_FZ.append(FZ[train_idx])
        train_FX.append(FX[train_idx])
        train_Y.append(Y[train_idx])
        test_FZ.append(FZ[test_idx])
        test_FX.append(FX[test_idx])
        test_Y.append(Y[test_idx])
    return (
        jnp.stack(train_FZ),
        jnp.stack(train_FX),
        jnp.stack(train_Y),
        jnp.stack(test_FZ),
        jnp.stack(test_FX),
        jnp.stack(test_Y),
    )


@jax.jit
def _cv_tsls_grid_from_feature_splits(FZ_train, FX_train, Y_train, FZ_test, FX_test, Y_test, eta1_range, eta2_range):
    del FX_test

    def fold_grid(FZ_tr, FX_tr, Y_tr, FZ_te, Y_te):
        Y_te = Y_te.reshape((-1,))

        def eta1_errors(eta1):
            Ahat = _stage_one_features(FZ_tr, FX_tr, eta1)
            FXhat_te = jnp.einsum("ij,bj->bi", Ahat, FZ_te)

            def eta2_error(eta2):
                bhat = _stage_two_features(FZ_tr, Y_tr, Ahat, eta2)
                pred = jnp.einsum("j,bj->b", bhat, FXhat_te)
                return jnp.mean((Y_te - pred) ** 2)

            return jax.vmap(eta2_error)(eta2_range)

        return jax.vmap(eta1_errors)(eta1_range)

    fold_errors = jax.vmap(fold_grid)(FZ_train, FX_train, Y_train, FZ_test, Y_test)
    return jnp.mean(fold_errors, axis=0)


def cv_tsls_grid_jit(Z, X, Y, mu, phi, eta1_range, eta2_range, n_splits=5, key=jax.random.key(0)):
    """
    Select (eta1, eta2) by k-fold CV of the full two-stage 2SLS criterion.

    Unlike the stagewise selector, every pair in the eta grid is fit through both
    2SLS stages on each training fold, then scored by held-out outcome MSE in
    the IV-predicted second-stage feature space Ahat mu(Z_test).
    Feature extraction is done once; the grid itself is compiled by JAX.
    """
    eta1_range = _as_eta_grid(eta1_range)
    eta2_range = _as_eta_grid(eta2_range)
    FZ = mu(Z)
    FX = phi(X)
    splits = _make_cv_feature_splits(FZ, FX, Y, int(n_splits), key)
    cv_errors = _cv_tsls_grid_from_feature_splits(*splits, eta1_range, eta2_range)
    best_eta_idx_flat = jnp.argmin(cv_errors)
    best_eta_idx_1, best_eta_idx_2 = jnp.unravel_index(best_eta_idx_flat, cv_errors.shape)
    return eta1_range[best_eta_idx_1], eta2_range[best_eta_idx_2], cv_errors


def validated_tsls_grid(Z, X, Y, mu, phi, eta1_range, eta2_range, n_splits=5, key=jax.random.key(5), return_eta=False, return_cv=False):
    eta1, eta2, cv_errors = cv_tsls_grid_jit(
        Z,
        X,
        Y,
        mu,
        phi,
        eta1_range=eta1_range,
        eta2_range=eta2_range,
        n_splits=n_splits,
        key=key,
    )
    Ahat = stage_one(Z, X, mu, phi, eta1, adaptive=False)
    bhat = stage_two(Z, Y, Ahat, mu, eta2, adaptive=False)
    outputs = [bhat]
    if return_eta:
        outputs.extend([eta1, eta2])
    if return_cv:
        outputs.append(cv_errors)
    if len(outputs) == 1:
        return outputs[0]
    return tuple(outputs)


def select_robust_min(arr,improvement_fraction):
    argmin=0
    local_min=arr[0]
    for i in range(1,len(arr)):
        if arr[i]/local_min < improvement_fraction:
            argmin=i
            local_min=arr[i]
    return argmin,local_min

def validated_tsls(Z1,X1,Z2,Y2,mu,phi,eta1_range,eta2_range,n_splits=5,key=jax.random.key(5),improvement_fraction=0.95,return_eta=False):
    k1,k2 = jax.random.split(key,2)
    eta1_range=jnp.sort(eta1_range)
    eta2_range=jnp.sort(eta2_range)
    _, cv_errors1  = cv_stage1(Z1,X1,mu,phi,eta1_range,n_splits,k1)
    eta1_idxmin,_ = select_robust_min(cv_errors1,improvement_fraction)
    eta1 = eta1_range[eta1_idxmin]
    Ahat = stage_one(Z1,X1,mu,phi,eta1,adaptive=False)
    _, cv_errors2 = cv_stage2(Z2,Y2,Ahat,mu,phi,eta2_range,n_splits,k2)
    eta2_idxmin,_ = select_robust_min(cv_errors2,improvement_fraction)
    eta2 = eta2_range[eta2_idxmin]
    bhat = stage_two(Z2,Y2,Ahat,mu,eta2,adaptive=False)
    if return_eta:
        return bhat,eta1,eta2
    else:
        return bhat

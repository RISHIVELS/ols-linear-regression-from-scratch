import math

class LinearRegressionScratch:
    # Initialised the parameters
    def __init__ (self):
        self.isFitted = False
        self.beta0 = 0
        self.beta1 = 0

    def __str__(self):
        return f"Beta0 : {self.beta0}, Beta1 : {self.beta1}"

    # compute the beta0 and beta1 values
    def fit (self,x,y):
        # compute the x and y mean
        self.x_mean = x.mean()
        self.y_mean = y.mean()
        # beta1 formula  = sum ((x-x_mean)*(y-y_mean)) / sum((x-x_mean)^2)
        self.beta1 = sum((x - self.x_mean)*(y - self.y_mean)) / sum((x - self.x_mean)**2)
        # beta0 formula  = sum(y) - beta1*(sum(x))
        self.beta0 = self.y_mean - self.beta1*self.x_mean
        # changing the fitted = true
        self.isFitted = True

    def predict(self,x):
        # If not trained throw error
        if (not self.isFitted):
            raise Exception('Model is not Fitted. Please train the model first!!!')
        self.y_pred = self.beta0 + self.beta1*x;
        return self.y_pred

    # Metrics
    # Mean square Error
    def mean_square_error(self,y_true,y_pred):
        if (len(y_true) != len(y_pred)):
            raise Exception("The size of y_pred and y_true does not match!!!")
        self.n = len(y_true)
        self.mse = 1/self.n * sum((y_true - y_pred)**2)
        return self.mse
        
    # Mean absolute error
    def mean_absolute_error(self,y_true,y_pred):
        if (len(y_true) != len(y_pred)):
            raise Exception("The size of y_pred and y_true does not match!!!")
        self.n = len(y_true)
        self.mae = 1/self.n * sum(abs(y_true - y_pred))
        return self.mae

    # Root mean square error
    def rootmean_square_error(self,y_true,y_pred):
        self.y_true = y_true
        if (len(y_true) != len(y_pred)):
            raise Exception("The size of y_pred and y_true does not match!!!")
        self.n = len(y_true)
        self.rmse = math.sqrt(sum((y_true - y_pred)**2)/self.n)
        return self.rmse

    def r2_score (self,y_true,y_pred):
        if (len(y_true) != len(y_pred)):
            raise Exception("The size of y_pred and y_true does not match!!!")
        self.numerator = sum((y_true - y_pred)**2)
        self.denomerator = sum((y_true - y_true.mean())**2)
        self.r2 = 1 - (self.numerator/self.denomerator)
        return self.r2

    # summart metric of the model
    def summary(self,y,y_pred):
        print("RMSE : ",self.rootmean_square_error(y,y_pred))
        print("R2_SCORE : ",self.r2_score(y,y_pred))
        print("MAE : ",self.mean_absolute_error(y,y_pred))
        print("MSE : ",self.mean_square_error(y,y_pred))
            
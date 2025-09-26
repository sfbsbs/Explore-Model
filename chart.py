import pandas as pd
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from sklearn.metrics import (
    r2_score,mean_squared_error
)

def printChart(model_name,model, X_test, y_test):
    st.subheader(f'{model_name}')
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test,y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)

    st.write(f'**R2 Score:**{r2:.2f}')    
    st.write(f'**Mean Squared Error Score:**{mse:.2f}')    
    st.write(f'**Root Mean Squared Error Score:**{rmse:.2f}')

    residuals = y_test - y_pred
    fig,ax = plt.subplots()
    sns.scatterplot(x=y_pred, y=residuals, ax=ax)
    ax.axhline(0,color='red',linestyle='--')
    ax.set_xlabel('Predicted values')    
    ax.set_ylabel('Residuals')    
    ax.set_title('Residual plot')
    st.pyplot(fig)

    if hasattr(model,'coef_'):
        importances = model.coef_
        feature_names = st.session_state['features']
        fi_fd = pd.DataFrame(
            {'Feature' : feature_names,
             'Coefficient' : importances}
        ).sort_values(by='Coefficient',ascending=False)
        fiig = px.bar(fi_fd, x='Feature',y='Coefficient',title='Feature Coefficients')
        st.plotly_chart(fiig)
"""Interactive presentation of the Walmart forecasting experiments."""
from pathlib import Path
from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.forecasting import LABELS, METHODS, generate_forecast, load_project, score_predictions

ROOT = Path(__file__).resolve().parent
GREEN, INK, GOLD, MUTED = '#087F73', '#152D32', '#E9B949', '#829396'
st.set_page_config(page_title='Walmart | Sales Forecasting', page_icon='📈', layout='wide')
st.markdown('''
<style>
.stApp {background:#f5f6f2;}
.block-container {padding:2.2rem 2.8rem 3rem;max-width:1500px;}
[data-testid="stHeader"] {background:rgba(245,246,242,.94);}
[data-testid="stSidebar"] {background:#102F33;}
[data-testid="stSidebar"] * {color:#e1ece9;}
[data-testid="stSidebar"] [data-baseweb="select"] * {color:#173c3c;}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {color:#9ab6b3;}
[data-testid="stSidebar"] hr {border-color:#2d4c4d;}
[data-testid="stSidebar"] .stRadio label {padding:.35rem 0;}
.brand {display:flex;gap:12px;align-items:center;margin-bottom:2rem;}
.brandmark {background:#e9b949;color:#153438!important;font-size:23px;font-weight:900;
 width:44px;height:44px;border-radius:13px;display:flex;align-items:center;justify-content:center;}
.brandtitle {font-size:19px;font-weight:750;letter-spacing:-.4px;line-height:1.15;}
.brandsub {font-size:10px;letter-spacing:2px;color:#99b8b2!important;margin-top:6px;}
.eyebrow {font-size:10px;font-weight:800;letter-spacing:2.4px;color:#087f73;margin:0 0 12px;}
.page-title {font-size:40px;line-height:1.12;letter-spacing:-1.7px;font-weight:750;margin:0 0 12px;color:#152d32;}
.page-subtitle {color:#64777a;font-size:14px;line-height:1.65;max-width:760px;margin-bottom:24px;}
.tag {display:inline-block;border:1px solid #d8e1da;background:#edf3ec;border-radius:20px;
 color:#49615c;font-size:11px;padding:6px 11px;margin-bottom:18px;}
.kpi {background:white;border:1px solid #e3e9e2;border-radius:16px;padding:19px 21px;min-height:126px;}
.kpi-label {font-size:11px;color:#6e8080;letter-spacing:.5px;margin-bottom:11px;}
.kpi-value {font-size:30px;line-height:1.1;font-weight:750;letter-spacing:-1px;color:#17383b;}
.kpi-note {font-size:11px;color:#849491;margin-top:11px;line-height:1.5;}
.section-head {font-size:20px;font-weight:700;letter-spacing:-.45px;color:#193b3d;margin:24px 0 4px;}
.section-note {font-size:12px;line-height:1.5;color:#728181;margin-bottom:12px;}
.insight {background:#e8f1eb;border:1px solid #d3e6d9;border-radius:14px;padding:18px 20px;
 color:#325b50;font-size:13px;line-height:1.75;margin:12px 0;}
.insight strong {color:#1d493f;}
.darkcard {background:#153b3f;border-radius:18px;padding:24px;color:#d8e7e1;margin:7px 0 15px;}
.darkcard .number {font-size:44px;font-weight:750;letter-spacing:-2px;color:#f6fcf6;line-height:1.3;}
.darkcard .small {font-size:11px;color:#9dbcb3;line-height:1.75;}
.footer-note {border-top:1px solid #dde4dc;padding-top:16px;margin-top:30px;font-size:11px;color:#82908a;}
[data-testid="stVerticalBlockBorderWrapper"] > div {border-color:#e0e7df!important;border-radius:16px!important;}
button[kind="primary"] {border-radius:10px;}
h3 {font-size:1.1rem!important;}
@media (max-width:760px) {
 .block-container {padding:1.5rem 1rem 2rem;}
 .page-title {font-size:31px;}
 .kpi-value {font-size:25px;}
}
</style>
''', unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def project_data():
    return load_project(ROOT)


@st.cache_data(show_spinner=False)
def cached_forecast(method):
    return generate_forecast(project_data()['raw'], method)


def money(value, compact=False):
    if compact:
        for suffix, divisor in [('B', 1e9), ('M', 1e6), ('K', 1e3)]:
            if abs(value) >= divisor:
                return f'${value/divisor:,.2f}{suffix}'
    return f'${value:,.0f}'


def intro(eyebrow, title, subtitle):
    st.markdown(f'<div class="eyebrow">{escape(eyebrow)}</div><div class="page-title">{escape(title)}</div>'
                f'<div class="page-subtitle">{escape(subtitle)}</div>', unsafe_allow_html=True)


def section(title, note=''):
    st.markdown(f'<div class="section-head">{escape(title)}</div>'
                f'<div class="section-note">{escape(note)}</div>', unsafe_allow_html=True)


def cards(items):
    for column, (label, value, note) in zip(st.columns(len(items)), items):
        with column:
            st.markdown(f'<div class="kpi"><div class="kpi-label">{escape(label)}</div>'
                        f'<div class="kpi-value">{escape(str(value))}</div>'
                        f'<div class="kpi-note">{escape(note)}</div></div>', unsafe_allow_html=True)


def style_chart(fig, height=340):
    fig.update_layout(height=height, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family='Arial, sans-serif', color=INK, size=11), margin=dict(l=10,r=15,t=15,b=10),
        legend=dict(orientation='h', y=1.1, x=0, font=dict(size=11)),
        hovermode='x unified', hoverlabel=dict(bgcolor='white', font_size=12))
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor='#dfe7df')
    fig.update_yaxes(gridcolor='#e4eae3', zeroline=False, tickprefix='$', tickformat='~s')
    return fig


def show_chart(fig, key):
    st.plotly_chart(fig, width='stretch', key=key,
                    config={'displaylogo':False, 'modeBarButtonsToRemove':['lasso2d','select2d']})


def scope(frame):
    return frame if selected_store == 'All stores' else frame[frame.Store == selected_store]


def csv_download(label, frame, filename, key):
    st.download_button(label, frame.to_csv(index=False).encode('utf-8'), filename,
                       mime='text/csv', key=key, width='stretch')


try:
    bundle = project_data()
except (OSError, ValueError, KeyError) as error:
    st.error(f'Could not load project files: {error}')
    st.info('Keep app.py, data/, and outputs/ together in the extracted project directory.')
    st.stop()

raw = bundle['raw']
with st.sidebar:
    st.markdown('<div class="brand"><div class="brandmark">W</div><div>'
                '<div class="brandtitle">Sales Forecasting</div><div class="brandsub">WALMART · RETAIL LAB</div>'
                '</div></div>', unsafe_allow_html=True)
    st.caption('WORKSPACE')
    page = st.radio('Navigation', ['Overview','Store explorer','Model lab','Seasonality','Next-week forecast'],
                    label_visibility='collapsed', key='navigation')
    st.divider()
    st.caption('DATA SCOPE')
    selected_store = st.selectbox('Store', ['All stores'] + sorted(raw.Store.unique().tolist()),
        format_func=lambda x: x if isinstance(x,str) else f'Store {x:02d}', key='store_scope')
    scope_label = 'All 45 stores' if selected_store == 'All stores' else f'Store {selected_store:02d}'
    st.caption('Store scope applies to Overview, Store explorer, and Next-week forecast. Model lab and Seasonality use all stores.')
    st.divider()
    st.caption('HISTORICAL DATASET')
    st.markdown('**Feb 2010 — Oct 2012**')
    st.caption('143 weeks · 45 stores\n\nElevvo · Machine Learning · Level 3')
    st.markdown('[Dataset source ↗](https://www.kaggle.com/datasets/yasserh/walmart-dataset)')

if page == 'Overview':
    intro('RETAIL INTELLIGENCE / OVERVIEW', 'Every week tells a sales story.',
          'Explore historical demand, examine forecast performance, and see what changes from one store to the next.')
    st.markdown(f'<span class="tag">{scope_label} · Feb 2010 – Oct 2012</span>',unsafe_allow_html=True)
    selected_raw, selected_test = scope(raw), scope(bundle['predictions'])
    values = score_predictions(selected_test)
    baseline_values = score_predictions(selected_test,'LastWeek')
    improvement = 100*(baseline_values['MAE']-values['MAE'])/baseline_values['MAE'] if baseline_values['MAE'] else 0
    cards([
        ('HISTORICAL SALES',money(selected_raw.Weekly_Sales.sum(),True),'Sum across the selected history'),
        ('AVG. STORE / WEEK',money(selected_raw.Weekly_Sales.mean(),True),'Historical average, not a forecast'),
        ('TEST WAPE',f"{values['WAPE']:.2f}%",'Random Forest · Aug–Oct 2012'),
        ('TEST MAE',money(values['MAE'],True),'Average absolute error / store-week'),
    ])
    left,right = st.columns([2.2,1],gap='large')
    with left:
        section('The shape of demand','Weekly sales across the selected stores. Hover to inspect individual weeks.')
        weekly = selected_raw.groupby('Date').Weekly_Sales.sum()
        fig=go.Figure(go.Scatter(x=weekly.index,y=weekly.values,mode='lines',name='Actual sales',
            line=dict(color=GREEN,width=2.5),fill='tozeroy',fillcolor='rgba(8,127,115,.09)'))
        show_chart(style_chart(fig,345),'overview_history')
    with right:
        section('Forecast performance','Original held-out test · 13 weeks')
        st.markdown(f'<div class="darkcard"><div class="small">MAE VS LAST-WEEK BASELINE</div>'
                    f'<div class="number">{improvement:+.1f}%</div><div class="small">MAE reduction for {scope_label.lower()}.'
                    '<br>Positive values indicate lower error.</div></div>',unsafe_allow_html=True)
        st.markdown('<div class="insight"><strong>A different period can change the winner.</strong><br>'
                    'The 52-week seasonal baseline leads the three-fold temporal comparison. '
                    'Explore Model lab to compare periods.</div>',unsafe_allow_html=True)
    section('Actual vs forecast','Random Forest predictions on the original test period. Earlier realized sales are available each week.')
    weekly_test=selected_test.groupby('Date')[['Actual','Predicted']].sum()
    fig=go.Figure()
    for name,color in [('Actual',INK),('Predicted',GREEN)]:
        fig.add_trace(go.Scatter(x=weekly_test.index,y=weekly_test[name],name=name,mode='lines+markers',
            line=dict(color=color,width=2.5),marker=dict(size=5)))
    show_chart(style_chart(fig,300),'overview_test')

elif page == 'Store explorer':
    intro('RETAIL INTELLIGENCE / STORE EXPLORER','Go from the trend to the detail.',
          'Choose a store in the sidebar, inspect a test-period date range, and compare Random Forest with two historical baselines.')
    predictions=scope(bundle['predictions']).copy()
    minimum,maximum=predictions.Date.min().date(),predictions.Date.max().date()
    date_range=st.date_input('Test period',value=(minimum,maximum),min_value=minimum,max_value=maximum,
                            key='test_dates')
    if len(date_range)!=2:
        st.info('Choose both a start date and an end date to display results.')
        st.stop()
    start,end=map(pd.Timestamp,date_range)
    filtered=predictions[(predictions.Date>=start)&(predictions.Date<=end)]
    if filtered.empty:
        st.info('There are no weekly observations in this date range. Choose a range containing a Friday.')
        st.stop()
    scores=score_predictions(filtered)
    cards([('SELECTED SCOPE',scope_label,f'{filtered.Date.nunique()} test weeks'),
           ('MAE',money(scores['MAE']),'Per store-week in this selection'),
           ('WAPE',f"{scores['WAPE']:.2f}%",'Absolute error / actual sales'),
           ('RMSE',money(scores['RMSE']),'Larger errors carry more weight')])
    series=st.multiselect('Chart series',['Actual','Predicted','LastWeek','Seasonal52'],
                          default=['Actual','Predicted'],key='chart_series')
    section('Sales over the selected weeks',scope_label)
    if series:
        chart_data=filtered.groupby('Date')[series].sum()
        colors={'Actual':INK,'Predicted':GREEN,'LastWeek':MUTED,'Seasonal52':GOLD}
        fig=go.Figure()
        for name in series:
            fig.add_trace(go.Scatter(x=chart_data.index,y=chart_data[name],name=name,mode='lines+markers',
                line=dict(color=colors[name],width=2.4)))
        show_chart(style_chart(fig,365),'explorer_chart')
    else:
        st.info('Select at least one series to draw the chart.')
    left,right=st.columns([2,1],gap='large')
    with left:
        section('Prediction details','Values are in USD. These are saved held-out predictions, not refitted results.')
        st.dataframe(filtered.sort_values(['Date','Store']),hide_index=True,width='stretch',
            column_config={column:st.column_config.NumberColumn(format='$%.2f') for column in
                ['Actual','Predicted','LastWeek','Seasonal52','Absolute_Error']})
    with right:
        section('Export this selection')
        csv_download('Download predictions · CSV',filtered,'filtered_test_predictions.csv','download_predictions')
        st.caption('Exports the selected store scope and date range, including both baselines.')

elif page == 'Model lab':
    intro('RETAIL INTELLIGENCE / MODEL LAB','A fair comparison across time.',
          'Read the original holdout results alongside three expanding temporal validation folds. These experiments cover different periods.')
    st.markdown('<span class="tag">Global experiment · all 45 stores</span>',unsafe_allow_html=True)
    cv=bundle['cv'].sort_values('MAE_mean_USD')
    leader=cv.iloc[0]
    cards([('ORIGINAL TEST METHOD','Random Forest','Selected by original validation MAE'),
           ('LOWEST MEAN CV MAE',leader['model'],'Across three development folds'),
           ('TEMPORAL FOLDS','3','13 validation weeks per fold')])
    comparison=st.radio('Experiment',['Temporal cross-validation','Original held-out test','Original validation'],
                        horizontal=True,key='experiment')
    if comparison=='Temporal cross-validation':
        section('Cross-validation results','Mean error across folds. Error bars show fold-to-fold MAE standard deviation.')
        fig=go.Figure(go.Bar(x=cv.MAE_mean_USD,y=cv.model,orientation='h',
            marker_color=[GREEN if name==leader['model'] else '#adc9be' for name in cv.model],
            error_x=dict(type='data',array=cv.MAE_std_USD,color=INK),
            hovertemplate='%{y}<br>Mean MAE: $%{x:,.0f}<extra></extra>'))
        fig.update_yaxes(autorange='reversed')
        fig=style_chart(fig,340)
        fig.update_xaxes(tickprefix='$',tickformat='~s')
        fig.update_yaxes(tickprefix='',tickformat=None)
        show_chart(fig,'model_cv')
        st.dataframe(cv,hide_index=True,width='stretch')
        section('Expanding time windows','Every validation week follows its training period. No fold includes the original test period.')
        st.dataframe(bundle['splits'],hide_index=True,width='stretch')
        fold_metrics=bundle['cv_folds']
        fig=go.Figure()
        for method,color in [('LastWeek',MUTED),('RandomForest',GREEN),('LightGBM',GOLD),('Seasonal52',INK)]:
            rows=fold_metrics[fold_metrics.model==method]
            fig.add_trace(go.Scatter(x=rows.fold,y=rows.WAPE_pct,name=LABELS[method],mode='lines+markers',
                                    line=dict(color=color,width=2.4)))
        fig=style_chart(fig,300)
        fig.update_xaxes(tickmode='array',tickvals=[1,2,3],title='Temporal fold')
        fig.update_yaxes(tickprefix='',ticksuffix='%',title='WAPE')
        show_chart(fig,'model_fold_scores')
        csv_download('Download CV summary · CSV',cv,'temporal_cv_summary.csv','download_cv')
    else:
        frame=bundle['test' if comparison=='Original held-out test' else 'validation']
        section(comparison,'Lower MAE, RMSE and WAPE indicate less error. WAPE is not accuracy.')
        st.dataframe(frame,hide_index=True,width='stretch')
    st.markdown('<div class="insight"><strong>Keep the experiments separate.</strong><br>'
        'The LightGBM extension evaluates development periods only, after the original test had been inspected. '
        'It does not reuse that test to select a new model or claim a new independent result.</div>',unsafe_allow_html=True)

elif page == 'Seasonality':
    intro('RETAIL INTELLIGENCE / SEASONALITY','Separate the signal from the season.',
          'STL decomposition separates the original training history into a long-term trend, a repeating seasonal pattern, and residual changes.')
    components=bundle['components']
    cards([('TRAINING HISTORY',f'{len(components)} weeks','Total sales across all 45 stores'),
           ('SEASONAL PERIOD','52 weeks','Approximate annual cycle'),
           ('DECOMPOSITION','Robust STL','Descriptive analysis on training only')])
    section('A closer look at the components','Global view. The decomposition is not recalculated from the sidebar store selection.')
    selection=st.multiselect('Components',['Observed','Trend','Seasonal','Residual'],
                            default=['Observed','Trend','Seasonal','Residual'],key='components')
    if selection:
        fig=make_subplots(rows=len(selection),cols=1,shared_xaxes=True,
                          subplot_titles=selection,vertical_spacing=min(.09,.25/max(1,len(selection)-1)))
        for row,name in enumerate(selection,start=1):
            fig.add_trace(go.Scatter(x=components.Date,y=components[name],name=name,mode='lines',
                          line=dict(color={'Observed':INK,'Trend':GREEN,'Seasonal':GOLD,'Residual':'#8b72a8'}[name],
                                    width=2)),row=row,col=1)
        fig=style_chart(fig,max(300,len(selection)*180))
        fig.update_layout(showlegend=False)
        show_chart(fig,'seasonality_components')
    else:
        st.info('Select a component to display its decomposition curve.')
    st.markdown('<div class="insight"><strong>Interpret with care.</strong><br>'
        'The training history contains slightly more than two annual cycles. STL may absorb noise into seasonality; '
        'small residuals do not establish forecast accuracy. These retrospectively smoothed components are not used as prediction features.</div>',
        unsafe_allow_html=True)
    csv_download('Download seasonal components · CSV',components,'seasonal_components.csv','download_components')

else:
    intro('RETAIL INTELLIGENCE / NEXT-WEEK FORECAST','Turn the history into a forecast.',
          'Choose a method and generate a one-week-ahead forecast for the selected store scope. Regression models are fitted on all available history when you generate.')
    forecast_date=raw.Date.max()+pd.Timedelta(days=7)
    st.markdown(f'<span class="tag">Forecast date · {forecast_date:%d %b %Y} · historical dataset</span>',unsafe_allow_html=True)
    method=st.selectbox('Forecast method',METHODS,format_func=lambda value:LABELS[value],key='forecast_method')
    st.caption('The original test evaluated Random Forest. Other methods shown here do not inherit its test score. '
               'The seasonal 52-week baseline had the lowest mean temporal CV MAE.')
    if st.button('Generate forecast',type='primary',key='generate_forecast'):
        with st.spinner('Fitting the selected method and generating next-week sales…'):
            st.session_state['generated_forecast']=cached_forecast(method)
    generated=st.session_state.get('generated_forecast')
    if generated is not None and generated.Method.iloc[0]==method:
        active=generated.copy()
        status='Generated from the selected method'
    elif method=='RandomForest':
        active=bundle['forecast'].copy()
        status='Saved Random Forest forecast · generate to recompute'
    else:
        st.info('Choose Generate forecast to fit this method and display its predictions.')
        active=None
    if active is not None:
        view=scope(active)
        previous=scope(raw[raw.Date==raw.Date.max()]).Weekly_Sales.sum()
        total=view.Forecast_Weekly_Sales.sum()
        change=100*(total-previous)/previous if previous else 0
        cards([('FORECAST SALES',money(total,True),scope_label),
               ('VS LAST OBSERVED WEEK',f'{change:+.2f}%','Forecast change, not actual growth'),
               ('FORECAST DATE',f'{forecast_date:%d %b %Y}','One week after the last observation')])
        section('Recent history and next-week estimate',status)
        history=scope(raw).groupby('Date').Weekly_Sales.sum().tail(20)
        fig=go.Figure(go.Scatter(x=history.index,y=history.values,name='Observed sales',mode='lines+markers',
            line=dict(color=INK,width=2.5),marker=dict(size=4)))
        fig.add_trace(go.Scatter(x=[history.index[-1],forecast_date],y=[history.iloc[-1],total],
            name='Next-week forecast',mode='lines+markers',line=dict(color=GREEN,width=3,dash='dot'),
            marker=dict(size=[5,12],symbol=['circle','diamond'])))
        show_chart(style_chart(fig,350),'forecast_chart')
        st.dataframe(view,hide_index=True,width='stretch',
                     column_config={'Forecast_Weekly_Sales':st.column_config.NumberColumn(format='$%.2f')})
        csv_download('Download forecast · CSV',view,'next_week_forecast.csv','download_forecast')
    st.caption('Actual sales after 26 Oct 2012 are not included in this dataset. No accuracy score is available for the generated next-week forecast.')

st.markdown('<div class="footer-note">Walmart Sales Forecasting · Historical dataset, 2010–2012 · '
            'Rolling one-week-ahead evaluation · Educational project</div>',unsafe_allow_html=True)

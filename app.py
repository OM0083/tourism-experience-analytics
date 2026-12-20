import streamlit as st
import pandas as pd
import joblib
st.set_page_config(page_title="Tourism Explorer",layout="wide")
@st.cache_resource
def load():
    return pd.read_csv('summary.csv'),joblib.load('models.joblib'),pd.read_csv('similarity.csv',index_col=0)
origins=pd.read_csv('origins.csv').set_index('Country').Region
d,models,h=load()
st.caption('TOURISM EXPERIENCE ANALYTICS    /    2013 TO 2022')
st.title('Tourism Explorer')
overview,predict,suggest,results=st.tabs(['Overview','Trip predictions','Recommendations','Model results'])
with overview:
    a,b=st.columns(2)
    years=a.slider('Visit years',2013,2022,(2013,2022))
    modes=b.multiselect('Travel groups (empty includes all)',sorted(d.VisitMode.unique()))
    v=d[d.VisitYear.between(*years)]
    if modes:
        v=v[v.VisitMode.isin(modes)]
    if v.empty:
        st.info('No records for this selection.')
    else:
        a,b,c=st.columns(3)
        a.metric("Visits",f"{v.Visits.sum():,}")
        b.metric("Sites",v.Attraction.nunique())
        c.metric("Mean rating",f"{v.Stars.sum()/v.Visits.sum():.2f} / 5")
        def totals(col):
            return v.groupby(col).Visits.sum().nlargest(10)
        a,b=st.columns(2)
        for panel,col,label in [(a,'Attraction','Most visited sites'),(b,'VisitMode','Travel groups')]:
            panel.subheader(label)
            panel.bar_chart(totals(col),horizontal=True,color='#097969',sort='-Visits')
        st.subheader('Visits by year')
        st.line_chart(v.groupby('VisitYear').Visits.sum())
        st.caption('Full sample: 33,530 visitors. This demo uses aggregate counts. Filters apply to Overview only.')
        st.dataframe(v.groupby(['Attraction','AttractionType']).agg({'Visits':'sum','Stars':'sum'}).assign(Rating=lambda x:x.Stars/x.Visits).drop(columns='Stars').round(2))
with predict:
    st.subheader('Estimate a travel group and rating')
    a,b=st.columns(2)
    country=a.selectbox('Home country',sorted(origins.index))
    month=a.selectbox('Month',range(1,13))
    site=b.selectbox('Attraction',sorted(d.Attraction.unique()))
    region=origins.loc[country]
    x=pd.DataFrame([dict(Attraction=site,Country=country,Region=region,VisitMonth=month)])
    clf=models['VisitMode']
    mode=clf.predict(x)[0]
    group=b.selectbox('Group for rating estimate',['Use prediction']+list(clf.classes_))
    x['VisitMode']=mode if group=='Use prediction' else group
    a.metric('Likely travel group',mode)
    b.metric('Estimated rating',f"{models['Rating'].predict(x).clip(1,5)[0]:.2f} / 5")
    st.caption('Group selection only affects the rating. Predictions are uncertain, especially for rare groups.')
    st.bar_chart(pd.Series(clf.predict_proba(x.drop(columns='VisitMode'))[0],index=clf.classes_,name='Probability'))
with suggest:
    st.subheader("Five places to explore")
    liked=st.multiselect("Choose places you enjoyed",list(h.columns),default=["Waterbom Bali"],max_selections=10)
    stats=d.groupby("Attraction")[["Visits","Stars"]].sum()
    stats["Mean rating"]=stats.pop("Stars")/stats.Visits
    if liked:
        picks=h.loc[liked].mean().drop(liked).nlargest(5).index
        st.caption("Ranked by average similarity to your choices using historical visitor ratings.")
    else:
        picks=stats.Visits.nlargest(5).index
        st.caption("Showing the most popular sites until you choose a favorite.")
    st.table(stats.loc[picks].round(2))
with results:
    st.subheader('Validation and test results')
    st.caption('2018 = validation. 2019 = test period 2019 to 2022. Precision, recall and F1 are macro averages.')
    s=pd.read_csv('scores.csv')
    for col in ['accuracy','MSE']:
        st.dataframe(s.dropna(subset=[col]).dropna(axis=1,how='all'),hide_index=True)
    st.write('Offline history-based recommender (separate from the favorites demo): MAP@5 = 0.388 across 496 eligible returning visitors.')
    st.write('The rating model explains only 9.3% of test variation. Treat estimates as rough averages.')

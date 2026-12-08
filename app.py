
import io
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="MarketPulse | Customer Intelligence", page_icon="📊", layout="wide", initial_sidebar_state="expanded")

# --------------------------- Theme ---------------------------
st.markdown("""
<style>
:root { --mp-blue:#2563eb; --mp-navy:#102a43; --mp-bg:#f5f8fc; }
.stApp { background:var(--mp-bg); }
[data-testid="stSidebar"] { background:#fff; border-right:1px solid #e5eaf1; }
.block-container { padding-top:1.5rem; padding-bottom:3rem; max-width:1500px; }
.mp-hero { background:linear-gradient(115deg,#ffffff,#edf5ff); border:1px solid #dce8f8; border-radius:18px; padding:26px 30px; margin-bottom:18px; }
.mp-eyebrow { color:#2563eb; letter-spacing:2px; font-size:11px; font-weight:800; text-transform:uppercase; }
.mp-title { color:#102a43; font-size:34px; font-weight:800; margin:5px 0 3px; }
.mp-sub { color:#62748a; font-size:15px; }
.kpi { background:#fff; border:1px solid #e4eaf2; border-radius:14px; padding:16px 18px; min-height:110px; box-shadow:0 2px 8px rgba(16,42,67,.03); }
.kpi-label { color:#6b7c93; font-size:12px; font-weight:600; }
.kpi-value { color:#102a43; font-size:27px; font-weight:800; margin-top:7px; }
.kpi-note { color:#718096; font-size:11px; margin-top:2px; }
.section-head { color:#102a43; font-size:20px; font-weight:750; margin:12px 0 2px; }
.small-note { color:#718096; font-size:12px; }
div[data-testid="stMetric"] { background:#fff; border:1px solid #e4eaf2; padding:14px 16px; border-radius:14px; }
.stButton>button { border-radius:9px; font-weight:650; }
</style>
""", unsafe_allow_html=True)

# --------------------------- Demo data ---------------------------
@st.cache_data(show_spinner=False)
def make_retail_demo(seed=41, n_customers=850, n_invoices=5200):
    rng=np.random.default_rng(seed)
    start=pd.Timestamp("2023-01-01")
    customers=np.array([f"C{i:05d}" for i in range(1,n_customers+1)])
    products=np.array([f"P{i:04d}" for i in range(1,81)])
    names=[f"Product {i:02d}" for i in range(1,81)]
    # Popularity-weighted product choices; basket affinity creates meaningful co-purchases.
    probs=np.array([1/(i+2)**0.78 for i in range(80)]); probs=probs/probs.sum()
    rows=[]
    customer_weights=rng.lognormal(0,.8,n_customers); customer_weights/=customer_weights.sum()
    for inv in range(n_invoices):
        cust=rng.choice(customers,p=customer_weights)
        date=start+pd.Timedelta(days=int(rng.integers(0,730)))+pd.Timedelta(minutes=int(rng.integers(0,1440)))
        size=int(rng.integers(1,6))
        anchor=int(rng.choice(80,p=probs))
        # affinity cluster around anchor
        cluster=(anchor//10)*10
        candidates=np.arange(cluster,min(cluster+10,80))
        chosen=[anchor]
        while len(chosen)<size:
            use_cluster = rng.random() < .72
            pool = candidates if use_cluster else np.arange(80)
            pool_probs = probs[candidates] / probs[candidates].sum() if use_cluster else probs
            c=int(rng.choice(pool,p=pool_probs))
            if c not in chosen: chosen.append(c)
        for p in chosen:
            qty=int(rng.integers(1,5))
            price=float(np.round(rng.uniform(4,85)*(1+(p%7)*.08),2))
            rows.append((cust,f"INV{inv:06d}",date,products[p],names[p],qty,price,"United Kingdom"))
    demo = pd.DataFrame(rows,columns=["CustomerID","InvoiceNo","InvoiceDate","StockCode","Description","Quantity","UnitPrice","Country"])
    demo["Revenue"] = demo["Quantity"] * demo["UnitPrice"]
    return demo

@st.cache_data(show_spinner=False)
def make_churn_demo(seed=23,n=1800):
    rng=np.random.default_rng(seed)
    tenure=rng.integers(1,73,n)
    monthly=np.round(rng.uniform(22,125,n),2)
    contract=rng.choice(["Month-to-month","One year","Two year"],n,p=[.58,.25,.17])
    internet=rng.choice(["Fiber optic","DSL","No"],n,p=[.48,.36,.16])
    risk=.12 + .22*(contract=="Month-to-month") + .10*(internet=="Fiber optic") - .0025*tenure + .0015*(monthly-60)
    risk=np.clip(risk,.03,.82)
    churn=np.where(rng.random(n)<risk,"Yes","No")
    return pd.DataFrame({"CustomerID":[f"T{i:05d}" for i in range(n)],"Tenure":tenure,"MonthlyCharges":monthly,"Contract":contract,"InternetService":internet,"Churn":churn})

def normalize_retail(df):
    cols={str(c).strip().lower().replace(" ","").replace("_",""):c for c in df.columns}
    aliases={
        "customer":["customerid","customerid."],"invoice":["invoiceno","invoice","invoicenumber"],
        "date":["invoicedate","date","transactiondate"],"product":["stockcode","productid","product","item"],
        "description":["description","productname","itemdescription"],"quantity":["quantity","qty"],
        "price":["unitprice","price","unitcost"]
    }
    mapping={}
    for k,opts in aliases.items():
        found=next((cols[o] for o in opts if o in cols),None)
        if found is not None: mapping[k]=found
    required=["customer","invoice","date","product","quantity","price"]
    missing=[x for x in required if x not in mapping]
    if missing: return None, missing
    out=pd.DataFrame({
        "CustomerID":df[mapping["customer"]].astype(str),
        "InvoiceNo":df[mapping["invoice"]].astype(str),
        "InvoiceDate":pd.to_datetime(df[mapping["date"]],errors="coerce"),
        "StockCode":df[mapping["product"]].astype(str),
        "Quantity":pd.to_numeric(df[mapping["quantity"]],errors="coerce"),
        "UnitPrice":pd.to_numeric(df[mapping["price"]],errors="coerce")
    })
    out["Description"]=df[mapping["description"]].astype(str) if "description" in mapping else out["StockCode"]
    out=out.dropna(subset=["InvoiceDate","Quantity","UnitPrice"])
    out=out[(out["Quantity"]>0)&(out["UnitPrice"]>0)&(~out["InvoiceNo"].str.startswith("C"))]
    out=out[out["CustomerID"].notna() & (out["CustomerID"].str.lower()!="nan")]
    out["Revenue"]=out["Quantity"]*out["UnitPrice"]
    return out, []

def calculate_rfm(df, recency_days=90, min_frequency=2, min_monetary=100):
    if "Revenue" not in df.columns:
        df = df.copy()
        df["Revenue"] = pd.to_numeric(df["Quantity"], errors="coerce") * pd.to_numeric(df["UnitPrice"], errors="coerce")
    ref=df.InvoiceDate.max()+pd.Timedelta(days=1)
    x=df.groupby("CustomerID").agg(Recency=("InvoiceDate",lambda s:(ref-s.max()).days),
       Frequency=("InvoiceNo","nunique"),Monetary=("Revenue","sum")).reset_index()
    def segment(r):
        if r.Recency<=recency_days and r.Frequency>=min_frequency and r.Monetary>=min_monetary: return "Champions"
        if r.Recency>recency_days and r.Frequency>=min_frequency and r.Monetary>=min_monetary: return "At Risk"
        if r.Recency<=recency_days and r.Frequency<min_frequency: return "Recent / Low Frequency"
        if r.Monetary<min_monetary: return "Low Value"
        return "Needs Attention"
    x["Segment"]=x.apply(segment,axis=1)
    return x

def association_rules(df,min_support=.012,min_lift=1.15,max_len=3,max_invoices=3500):
    baskets=df[["InvoiceNo","StockCode"]].drop_duplicates()
    invs=baskets.InvoiceNo.unique()
    if len(invs)>max_invoices:
        keep=set(invs[-max_invoices:]); baskets=baskets[baskets.InvoiceNo.isin(keep)]
    tx=[set(g.StockCode) for _,g in baskets.groupby("InvoiceNo")]
    n=len(tx)
    if n<2:return pd.DataFrame()
    from itertools import combinations
    counts={}
    for basket in tx:
        for k in range(1,max_len+1):
            for comb in combinations(sorted(basket),k):
                counts[comb]=counts.get(comb,0)+1
    supports={k:v/n for k,v in counts.items()}
    rows=[]
    for items,sup in supports.items():
        if len(items)<2 or sup<min_support: continue
        for r in range(1,len(items)):
            for ant in combinations(items,r):
                cons=tuple(x for x in items if x not in ant)
                sa=supports.get(tuple(sorted(ant)),0)
                sc=supports.get(tuple(sorted(cons)),0)
                if sa and sc:
                    conf=sup/sa; lift=conf/sc
                    if lift>=min_lift:
                        rows.append({"Antecedents":" + ".join(ant),"Consequents":" + ".join(cons),"Support":sup,"Confidence":conf,"Lift":lift,"Transactions":counts[items]})
    if not rows:return pd.DataFrame()
    return pd.DataFrame(rows).drop_duplicates(["Antecedents","Consequents"]).sort_values(["Lift","Confidence"],ascending=False).head(100)

def money(v): return f"£{v:,.0f}"

# --------------------------- Sidebar ---------------------------
with st.sidebar:
    st.markdown("## 📊 MarketPulse")
    st.caption("Customer Segmentation & Marketing Intelligence")
    st.divider()
    page=st.radio("WORKSPACE",["Overview","Customer Segments","Product Intelligence","Marketing Simulator","Customer Loss & Value","Data & Reports","Churn Lab (Optional)"],index=0)
    st.divider()
    st.markdown("### DATA ENVIRONMENT")
    mode=st.radio("Select environment",["Demo Mode","Client Data Mode"],index=0,
                  help="Demo Mode uses clearly labeled synthetic data. Client Data Mode uses only the uploaded and validated file.")
    uploaded=st.file_uploader("Upload transaction data",type=["csv","xlsx"],help="Required: customer ID, invoice, purchase date, product, quantity and unit price.")
    st.caption("Demo and client data are strictly separated.")

# Resolve the selected data source. Client mode never falls back to demo.
if mode=="Demo Mode":
    retail=make_retail_demo()
    source_label="DEMO DATA · synthetic retail transactions"
    is_demo=True
else:
    is_demo=False
    retail=pd.DataFrame()
    source_label="CLIENT DATA"
    if uploaded is None:
        st.markdown("## Client data is not connected yet")
        st.info("Upload your transaction file to begin. No demo figures are shown in Client Data Mode.")
        st.markdown("**Required columns**")
        st.write("Customer ID · Invoice / Order ID · Invoice Date · Product / Stock Code · Quantity · Unit Price")
        st.markdown("**If your file is not structured this way:** contact us to discuss data mapping and a customized integration for your company's systems.")
        st.stop()
    try:
        raw=pd.read_csv(uploaded) if uploaded.name.lower().endswith(".csv") else pd.read_excel(uploaded)
        prepared,missing=normalize_retail(raw)
    except Exception as e:
        st.error(f"فایل قابل خواندن نیست: {e}")
        st.markdown("Please export the source data as CSV or Excel and contact us if you need a custom connector.")
        st.stop()
    if missing:
        st.markdown("## This file is not compatible with the current Retail template")
        st.warning("فایل شما در وضعیت فعلی برای تحلیل RFM و Next Basket آماده نیست. هیچ عدد یا نمودار دمو به‌جای داده واقعی شما نمایش داده نمی‌شود.")
        st.markdown("### Missing required fields")
        labels={"customer":"Customer ID","invoice":"Invoice / Order ID","date":"Purchase Date","product":"Product / Stock Code","quantity":"Quantity","price":"Unit Price"}
        for key in missing:
            st.markdown(f"- **{labels.get(key,key)}** — missing or not recognized")
        st.markdown("### How can we help?")
        st.write("می‌توانیم ساختار فایل شما را بررسی کنیم، ستون‌ها را به قالب موردنیاز نگاشت کنیم یا اتصال اختصاصی متناسب با نرم‌افزار فروش و CRM شرکت شما طراحی کنیم.")
        st.info("برای شخصی‌سازی، فایل نمونه (ترجیحاً بدون اطلاعات شناسایی مشتری) و نام نرم‌افزار یا سیستم مبدأ را برای تیم پیاده‌سازی ارسال کنید.")
        st.markdown("**Required data structure:** Customer ID, Invoice ID, Invoice Date, Product Code, Quantity, Unit Price.")
        st.stop()
    retail=prepared
    if retail.empty or retail["CustomerID"].nunique()==0:
        st.error("فایل خوانده شد، اما پس از پاک‌سازی هیچ تراکنش معتبر و دارای شناسه مشتری باقی نماند. لطفاً فیلترها و ساختار داده را بررسی کنید.")
        st.stop()
    source_label=f"CLIENT DATA · {uploaded.name}"

# Hero
st.markdown(f"""<div class="mp-hero"><div class="mp-eyebrow">MARKETING INTELLIGENCE WORKSPACE · {source_label.upper()}</div><div class="mp-title">MarketPulse</div><div class="mp-sub">Know your customers. Discover product opportunities. Make smarter marketing decisions.</div></div>""",unsafe_allow_html=True)

if retail.empty:
    st.warning("No compatible retail dataset is active. Select a demo source or upload a valid transaction file.")
    st.stop()

# Shared derived values
rfm=calculate_rfm(retail)
revenue=retail.Revenue.sum()
orders=retail.InvoiceNo.nunique()
customers=rfm.CustomerID.nunique()
aov=revenue/max(orders,1)
repeat=(rfm.Frequency>1).mean()*100
segment_counts=rfm.Segment.value_counts().rename_axis("Segment").reset_index(name="Customers")
monthly=retail.assign(Month=retail.InvoiceDate.dt.to_period("M").dt.to_timestamp()).groupby("Month",as_index=False).Revenue.sum()

def kpi(col,label,value,note=""):
    col.markdown(f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div><div class="kpi-note">{note}</div></div>',unsafe_allow_html=True)

if page=="Overview":
    st.markdown('<div class="section-head">Executive overview</div>',unsafe_allow_html=True)
    st.caption("A presentation-ready snapshot of customer value and purchasing behavior.")
    cs=st.columns(4)
    kpi(cs[0],"CUSTOMERS",f"{customers:,}","Unique identified customers")
    kpi(cs[1],"HISTORICAL REVENUE",money(revenue),"Transaction value in active dataset")
    kpi(cs[2],"AVERAGE ORDER VALUE",money(aov),"Revenue / unique invoices")
    kpi(cs[3],"REPEAT CUSTOMER RATE",f"{repeat:.1f}%","Customers with 2+ invoices")
    a,b=st.columns([1.35,1])
    with a:
        st.markdown("#### Revenue trend")
        st.plotly_chart(px.line(monthly,x="Month",y="Revenue",markers=True,template="plotly_white"),use_container_width=True)
    with b:
        st.markdown("#### Customer segment distribution")
        sc=segment_counts.sort_values("Customers",ascending=True)
        st.plotly_chart(px.bar(sc,x="Customers",y="Segment",orientation="h",text="Customers",template="plotly_white",color="Segment"),use_container_width=True)
    st.markdown("#### Where to focus")
    insights=[
      ("Protect high-value customers","Use VIP service, early access and personalized bundles for Champions."),
      ("Re-engage at-risk customers","Test a time-limited reminder or tailored offer; measure incremental return."),
      ("Grow low-frequency customers","Use complementary product recommendations and a second-purchase journey.")
    ]
    cols=st.columns(3)
    for c,(h,d) in zip(cols,insights):
        with c:
            st.markdown(f'<div class="kpi"><b>{h}</b><p class="mp-sub">{d}</p></div>',unsafe_allow_html=True)

elif page=="Customer Segments":
    st.markdown('<div class="section-head">Interactive RFM segmentation</div>',unsafe_allow_html=True)
    st.caption("Adjust the business rules and see the segment counts and customer value profile recalculate.")
    with st.sidebar:
        st.markdown("### RFM SCENARIO")
        recency=st.slider("Recent purchase window (days)",15,365,90,15)
        freq=st.slider("Minimum purchase frequency",1,12,2)
        monetary=st.slider("Minimum customer spend (£)",25,2000,100,25)
    rfm=calculate_rfm(retail,recency,freq,monetary)
    counts=rfm.Segment.value_counts().rename_axis("Segment").reset_index(name="Customers").sort_values("Customers",ascending=True)
    c1,c2,c3=st.columns(3)
    kpi(c1,"CUSTOMERS",f"{len(rfm):,}","In current dataset")
    kpi(c2,"SEGMENTS",f"{rfm.Segment.nunique()}","Rule-based groups")
    kpi(c3,"AT-RISK CUSTOMERS",f"{(rfm.Segment=='At Risk').sum():,}",f"{(rfm.Segment=='At Risk').mean()*100:.1f}% of customers")
    left,right=st.columns(2)
    with left:
        st.markdown("#### Customers by segment")
        st.plotly_chart(px.bar(counts,x="Customers",y="Segment",orientation="h",text="Customers",template="plotly_white",color="Segment"),use_container_width=True)
    with right:
        st.markdown("#### Monetary value by segment")
        val=rfm.groupby("Segment",as_index=False).Monetary.sum().sort_values("Monetary")
        st.plotly_chart(px.bar(val,x="Monetary",y="Segment",orientation="h",text_auto=".2s",template="plotly_white",color="Segment"),use_container_width=True)
    st.markdown("#### Customer explorer")
    seg=st.selectbox("Filter segment",["All"]+sorted(rfm.Segment.unique().tolist()))
    view=rfm if seg=="All" else rfm[rfm.Segment==seg]
    st.dataframe(view.sort_values("Monetary",ascending=False),use_container_width=True,hide_index=True)
    st.download_button("Download customer segments CSV",view.to_csv(index=False).encode("utf-8-sig"),"marketpulse_rfm_segments.csv","text/csv")

elif page=="Product Intelligence":
    st.markdown('<div class="section-head">Next Basket · Product intelligence</div>',unsafe_allow_html=True)
    st.caption("Apriori-style frequent itemsets and association rules. This is co-purchase intelligence, not a guaranteed next-order forecast.")
    with st.sidebar:
        st.markdown("### ASSOCIATION SETTINGS")
        support=st.slider("Minimum support",0.002,0.10,0.012,0.002,format="%.3f")
        lift=st.slider("Minimum lift",1.0,4.0,1.15,0.05)
        maxlen=st.select_slider("Maximum itemset size",options=[2,3,4],value=3)
    with st.spinner("Mining product associations…"):
        rules=association_rules(retail,support,lift,maxlen)
    c1,c2,c3=st.columns(3)
    kpi(c1,"TRANSACTIONS",f"{orders:,}","Unique invoices")
    kpi(c2,"PRODUCTS",f"{retail.StockCode.nunique():,}","Unique product codes")
    kpi(c3,"RULES FOUND",f"{len(rules):,}","Under selected thresholds")
    if rules.empty:
        st.info("No rules meet the current thresholds. Lower minimum support or lift.")
    else:
        l,r=st.columns(2)
        with l:
            st.markdown("#### Highest-lift product relationships")
            top=rules.head(12).sort_values("Lift")
            st.plotly_chart(px.bar(top,x="Lift",y="Antecedents",orientation="h",color="Confidence",template="plotly_white"),use_container_width=True)
        with r:
            st.markdown("#### Support vs confidence")
            st.plotly_chart(px.scatter(rules,x="Support",y="Confidence",size="Transactions",color="Lift",hover_data=["Antecedents","Consequents"],template="plotly_white"),use_container_width=True)
        st.markdown("#### Recommended product associations")
        st.dataframe(rules.head(50).style.format({"Support":"{:.1%}","Confidence":"{:.1%}","Lift":"{:.2f}"}),use_container_width=True,hide_index=True)
        st.download_button("Download association rules CSV",rules.to_csv(index=False).encode("utf-8-sig"),"marketpulse_basket_rules.csv","text/csv")
    st.markdown("#### Customer-level product suggestions")
    cust=st.selectbox("Choose a customer",sorted(retail.CustomerID.unique())[:500])
    latest=retail[retail.CustomerID==cust].sort_values("InvoiceDate").groupby("InvoiceNo").tail(100).sort_values("InvoiceDate")
    basket=latest.StockCode.astype(str).unique().tolist()
    st.write("Products in most recent observed invoice:",", ".join(basket[:12]))
    if not rules.empty:
        recs=rules[rules.Antecedents.apply(lambda x:any(p in x.split(" + ") for p in basket))]
        st.write("Association-based suggestions:")
        st.dataframe(recs[["Antecedents","Consequents","Confidence","Lift"]].head(10),use_container_width=True,hide_index=True)

elif page=="Marketing Simulator":
    st.markdown('<div class="section-head">Marketing scenario simulator</div>',unsafe_allow_html=True)
    st.caption("Explore assumptions and compare campaign economics. Outputs are scenario estimates, not guaranteed outcomes.")
    seg_counts=rfm.Segment.value_counts()
    seg_choice=st.selectbox("Target audience",seg_counts.index.tolist())
    audience=int(seg_counts[seg_choice])
    c1,c2,c3=st.columns(3)
    budget=c1.slider("Campaign budget (£)",500,50000,10000,500)
    discount=c2.slider("Discount offered (%)",0,40,10)
    response=c3.slider("Assumed response rate (%)",1,50,8)
    avg_order=float(rfm[rfm.Segment==seg_choice].Monetary.mean()/rfm[rfm.Segment==seg_choice].Frequency.mean()) if audience else aov
    reachable=st.slider("Reachable share of target segment (%)",10,100,80)
    reached=int(audience*reachable/100)
    responders=int(reached*response/100)
    incentive_cost=responders*avg_order*discount/100
    total_cost=budget+incentive_cost
    gross_revenue=responders*avg_order
    net_before_margin=gross_revenue-total_cost
    x1,x2,x3,x4=st.columns(4)
    kpi(x1,"TARGET CUSTOMERS",f"{audience:,}","Selected RFM segment")
    kpi(x2,"EST. RESPONSES",f"{responders:,}",f"{response}% assumed response")
    kpi(x3,"EST. REVENUE",money(gross_revenue),"Responses × estimated order value")
    kpi(x4,"CAMPAIGN COST",money(total_cost),"Budget + modeled discount cost")
    st.markdown("#### Scenario economics")
    scen=pd.DataFrame({"Metric":["Estimated revenue","Campaign cost","Revenue less campaign cost"],"Amount":[gross_revenue,total_cost,net_before_margin]})
    st.plotly_chart(px.bar(scen,x="Amount",y="Metric",orientation="h",text_auto=",.0f",template="plotly_white",color="Metric"),use_container_width=True)
    st.info(f"Marketing action: target **{seg_choice}** with a {discount}% incentive. Test the response assumption with a small controlled campaign before scaling. This model does not include product margin, organic purchases or incrementality.")

elif page=="Customer Loss & Value":
    st.markdown('<div class="section-head">Customer revenue at risk · Financial protection simulator</div>',unsafe_allow_html=True)
    st.caption("Estimate the revenue exposure from customer loss and model how retention activity could protect value. This is a scenario calculator, not a guaranteed forecast.")
    st.markdown("#### Business assumptions")
    a,b,c=st.columns(3)
    period=a.selectbox("Revenue basis",["Historical customer spend in this dataset","Average order value × expected orders"],index=0)
    churn_share=b.slider("Expected customer loss rate (%)",1,60,15)
    save_share=c.slider("Share of at-risk customers retained (%)",0,100,35)
    d,e,f=st.columns(3)
    margin=d.slider("Estimated contribution margin (%)",5,90,35,5)
    contact_cost=e.number_input("Retention cost per targeted customer (£)",min_value=0.0,max_value=10000.0,value=8.0,step=1.0)
    target_share=f.slider("Share of customers targeted (%)",10,100,80,5)
    avg_hist=float(rfm["Monetary"].mean()) if len(rfm) else 0.0
    if period=="Average order value × expected orders":
        orders_per_customer=float(rfm["Frequency"].mean()) if len(rfm) else 1.0
        avg_customer_value=aov*orders_per_customer
    else:
        avg_customer_value=avg_hist
    at_risk_customers=int(round(customers*churn_share/100))
    retained_customers=int(round(at_risk_customers*save_share/100))
    revenue_at_risk=at_risk_customers*avg_customer_value
    revenue_protected=retained_customers*avg_customer_value
    contribution_protected=revenue_protected*margin/100
    targeted=int(round(at_risk_customers*target_share/100))
    program_cost=targeted*contact_cost
    net_contribution=contribution_protected-program_cost
    x1,x2,x3,x4=st.columns(4)
    kpi(x1,"AVERAGE CUSTOMER VALUE",money(avg_customer_value),"Based on selected historical revenue basis")
    kpi(x2,"REVENUE AT RISK",money(revenue_at_risk),f"{at_risk_customers:,} customers assumed lost")
    kpi(x3,"REVENUE PROTECTED",money(revenue_protected),f"{retained_customers:,} customers assumed retained")
    kpi(x4,"NET CONTRIBUTION PROTECTED",money(net_contribution),"After estimated retention cost")
    st.markdown("#### How retention can reduce financial loss")
    bridge=pd.DataFrame({"Financial item":["Revenue at risk","Revenue protected by retention","Estimated contribution protected","Retention program cost","Net contribution protected"],"Amount":[revenue_at_risk,revenue_protected,contribution_protected,program_cost,net_contribution]})
    st.plotly_chart(px.bar(bridge,x="Amount",y="Financial item",orientation="h",text_auto=",.0f",template="plotly_white",color="Financial item"),use_container_width=True)
    st.markdown("#### Explain the value to a decision-maker")
    st.write(f"If **{churn_share}%** of customers were lost, the model estimates approximately **{money(revenue_at_risk)}** in historical customer revenue exposure. If retention activity saved **{save_share}%** of those at-risk customers, the modeled revenue protected would be **{money(revenue_protected)}**.")
    st.write(f"Using an assumed contribution margin of **{margin}%** and estimated program cost of **{money(program_cost)}**, the scenario shows **{money(net_contribution)}** net contribution protected.")
    st.warning("Important: these figures are estimates driven by the sliders and historical spend in the selected dataset. They are not observed churn, causal impact, profit, or guaranteed savings. For real decisions, use a defined time horizon, actual gross margin, measured churn and a controlled retention test.")
    st.download_button("Download financial scenario CSV",bridge.to_csv(index=False).encode("utf-8-sig"),"marketpulse_customer_loss_scenario.csv","text/csv")

elif page=="Data & Reports":
    st.markdown('<div class="section-head">Data quality & exports</div>',unsafe_allow_html=True)
    st.write(f"Active source: **{source_label}**")
    q1,q2,q3,q4=st.columns(4)
    kpi(q1,"ROWS",f"{len(retail):,}","Clean transaction lines")
    kpi(q2,"CUSTOMERS",f"{customers:,}","Identified customers")
    kpi(q3,"INVOICES",f"{orders:,}","Unique invoices")
    kpi(q4,"PRODUCTS",f"{retail.StockCode.nunique():,}","Unique products")
    st.markdown("#### Data preview")
    st.dataframe(retail.head(100),use_container_width=True,hide_index=True)
    st.download_button("Download cleaned transactions CSV",retail.to_csv(index=False).encode("utf-8-sig"),"marketpulse_clean_transactions.csv","text/csv")
    st.download_button("Download RFM summary CSV",rfm.to_csv(index=False).encode("utf-8-sig"),"marketpulse_rfm.csv","text/csv")
    st.caption("Privacy: data is processed in this app session. Do not upload personal or sensitive data unless you are authorized to do so.")

elif page=="Churn Lab (Optional)":
    st.markdown('<div class="section-head">Churn Lab · Optional independent module</div>',unsafe_allow_html=True)
    st.caption("This is deliberately separate from RFM and Basket. It does not change their calculations or data.")
    churn=make_churn_demo()
    st.info("This optional module uses a separate synthetic subscription dataset. It is a demonstration only, not a trained or validated churn prediction model.")
    threshold=st.slider("Flag customers with monthly charges above (£)",20,120,75)
    tenure_cut=st.slider("Flag customers with tenure below (months)",1,60,12)
    flagged=churn[(churn.MonthlyCharges>=threshold)&(churn.Tenure<=tenure_cut)]
    a,b,c=st.columns(3)
    kpi(a,"DEMO SUBSCRIBERS",f"{len(churn):,}","Synthetic churn dataset")
    kpi(b,"FLAGGED FOR REVIEW",f"{len(flagged):,}","Rule-based risk proxy")
    kpi(c,"FLAG SHARE",f"{len(flagged)/len(churn)*100:.1f}%","Not a model probability")
    st.plotly_chart(px.bar(churn.groupby("Churn").size().rename_axis("Churn").reset_index(name="Customers"),x="Churn",y="Customers",text="Customers",template="plotly_white"),use_container_width=True)
    st.markdown("#### Suggested retention actions")
    st.write("- Review month-to-month contracts with high monthly charges.")
    st.write("- Test service bundles or tenure-based loyalty offers.")
    st.write("- Compare contacted and holdout groups before claiming churn reduction.")
    st.dataframe(flagged.head(100),use_container_width=True,hide_index=True)

st.divider()
st.caption("MarketPulse demo · RFM + product association intelligence · Synthetic results are illustrative. Validate all assumptions against client data before business decisions.")

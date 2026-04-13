import streamlit as st, pandas as pd, numpy as np, plotly.graph_objects as go, io

st.set_page_config(page_title="Fraud Detection", page_icon="🔍", layout="wide")

F   = ['DSRI','GMI','AQI','SGI','DEPI','SGAI','LVGI','TATA']
TH  = {'DSRI':1.465,'GMI':1.193,'AQI':1.254,'SGI':1.607,'DEPI':1.077,'SGAI':1.041,'LVGI':1.111,'TATA':0.031}
RC  = {'DSRI':'Receivables inflated vs revenue','GMI':'Margins deteriorating',
       'AQI':'Asset quality declining','SGI':'Aggressive revenue growth',
       'DEPI':'Depreciation slowed','TATA':'Earnings far exceed cash flow ★'}
RAW = {'revenue','net_income','total_assets','total_liabilities','operating_cash_flow',
       'accounts_receivable','gross_profit','ebit','depreciation','capex'}
BG  = '#0f172a'
PL  = dict(paper_bgcolor=BG, plot_bgcolor=BG, height=230,
           margin=dict(t=10,b=0,l=0,r=0), font=dict(color='#94a3b8'))

def mscore(r):
    m = -4.84+0.920*r['DSRI']+0.528*r['GMI']+0.404*r['AQI']+0.892*r['SGI']+0.115*r['DEPI']-0.172*r['SGAI']+4.679*r['TATA']-0.327*r['LVGI']
    return round(m,3), round(float(np.clip(1/(1+np.exp(-m-2.22)),0,1))*100,1)

def compute_ratios(df):
    out = []
    for co, g in df.groupby('company'):
        g = g.sort_values('year').reset_index(drop=True)
        for i in range(1, len(g)):
            c, p = g.iloc[i], g.iloc[i-1]
            r,rp,ta,tp = c.revenue or 1,p.revenue or 1,c.total_assets or 1,p.total_assets or 1
            d, dp = c.depreciation or 1, p.depreciation or 1
            sga = lambda x,v: (x.gross_profit-x.ebit)/v if pd.notna(x.get('ebit')) else 0
            nc  = lambda x,t: t-(x.accounts_receivable+(x.get('inventory') or 0)+(x.get('capex') or 0))
            out.append({'company':co,'year':int(c.year),
                'DSRI':round((c.accounts_receivable/r)/((p.accounts_receivable/rp) or 1),3),
                'GMI': round((p.gross_profit/rp)/((c.gross_profit/r) or 1),3),
                'AQI': round((nc(c,ta)/ta)/((nc(p,tp)/tp) or 1),3), 'SGI':round(r/rp,3),
                'DEPI':round((dp/tp)/((d/ta) or 1),3), 'SGAI':round(sga(c,r)/(sga(p,rp) or 1e-9),3),
                'LVGI':round((c.total_liabilities/ta)/((p.total_liabilities/tp) or 1),3),
                'TATA':round((c.net_income-c.operating_cash_flow)/ta,4)})
    return pd.DataFrame(out)

def load(file):
    df = pd.read_csv(io.StringIO(file.read().decode()))
    df.columns = [c.strip() for c in df.columns]
    if any(c.lower() in RAW for c in df.columns):
        df.columns = [c.lower() for c in df.columns]
        if 'company' not in df.columns or 'year' not in df.columns:
            return st.error('Need "company" and "year" columns.') or None
        df = compute_ratios(df)
        if df.empty: return st.error('Need at least 2 years per company.') or None
    else:
        df = df.rename(columns={c:c.upper() for c in df.columns if c.upper() in F})
        df = df.rename(columns={c:'company' for c in df.columns if c.lower()=='company'})
        if miss := [f for f in F if f not in df.columns]:
            return st.error(f'Missing: {", ".join(miss)}') or None
    rows = []
    for _, r in df.iterrows():
        m, prob = mscore(r)
        rows.append({'Company':str(r.get('company',_)), 'Year':int(r['year']) if 'year' in r and r['year'] else '—',
                     **{f:r[f] for f in F}, 'M-Score':m, 'Fraud Risk %':prob,
                     'Verdict':'⚠ Fraud' if m>-1.78 else '✓ Legit'})
    return pd.DataFrame(rows)

# ── Header (mimics HTML gradient bar) ────────────────────────────────────────
st.title("🔍  Financial Statement Fraud Detection")
st.caption("Beneish M-Score  ·  Random Forest Classifier  ·  Academic Project 2025")
st.divider()

file = st.file_uploader("Upload a CSV — raw financials or pre-computed Beneish ratios", type='csv')
if not file:
    a, b = st.columns(2)
    a.info("**Raw financials:** company · year · revenue · net_income · total_assets · total_liabilities · operating_cash_flow · accounts_receivable · gross_profit · ebit · depreciation · capex")
    b.info("**Pre-computed ratios:** Company · DSRI · GMI · AQI · SGI · DEPI · SGAI · LVGI · TATA")
    st.stop()

df = load(file)
if df is None: st.stop()

fr, lg  = df[df.Verdict=='⚠ Fraud'], df[df.Verdict=='✓ Legit']
am      = df['M-Score'].mean()
risk    = f"{fr['Fraud Risk %'].mean():.1f}%" if len(fr) else "0%"
verdict = "🔴 Likely Manipulated" if am>-1.78 else ("🟡 Grey Zone" if am>-2.22 else "🟢 Likely Clean")

# ── KPI cards (matches HTML kpi-row with colored top border via metric) ───────
st.subheader("Overview")
k1,k2,k3,k4 = st.columns(4)
k1.metric("🏢  Companies Analysed", len(df),  border=True)
k2.metric("🚨  Flagged as Fraud",   len(fr),  f"{len(fr)/len(df)*100:.0f}% of total", delta_color="inverse", border=True)
k3.metric("✅  Appear Legitimate",  len(lg),  border=True)
k4.metric("📊  Avg M-Score",        f"{am:.2f}", verdict, delta_color="off", border=True)
st.divider()

# ── Charts row (matches HTML g3 grid) ────────────────────────────────────────
st.subheader("Analysis Results")
c1, c2, c3 = st.columns(3)

with c1:
    st.caption("Fraud vs Legitimate Split")
    fig = go.Figure(go.Pie(values=[len(lg),len(fr)], labels=['Legitimate','Fraudulent'],
                           hole=0.55, marker_colors=['#10b981','#ef4444'], textfont_size=11))
    fig.update_layout(**{**PL,'showlegend':True},
                      legend=dict(orientation='h', y=-0.08, font=dict(color='#94a3b8')))
    st.plotly_chart(fig, use_container_width=True)

with c2:
    st.caption("Fraud Probability per Company")
    top = df.sort_values('Fraud Risk %', ascending=False).head(25)
    fig2 = go.Figure(go.Bar(x=top['Company'].str[:12], y=top['Fraud Risk %'],
                            marker_color=['#ef4444' if v=='⚠ Fraud' else '#10b981' for v in top.Verdict],
                            marker_line_width=0))
    fig2.update_layout(**PL, showlegend=False,
                       xaxis=dict(tickangle=45, tickfont=dict(size=9), gridcolor=BG),
                       yaxis=dict(range=[0,115], title='%', gridcolor='#1e293b'))
    st.plotly_chart(fig2, use_container_width=True)

with c3:
    st.caption("Ratio Trigger Frequency")
    if len(fr):
        cnt = {f:int((fr[f]>TH[f]).sum()) for f in F}
        clr = ['#ef4444' if v/len(fr)>.6 else '#f59e0b' if v/len(fr)>.3 else '#3b82f6' for v in cnt.values()]
        fig3 = go.Figure(go.Bar(x=list(cnt.keys()), y=list(cnt.values()),
                                marker_color=clr, marker_line_width=0))
        fig3.update_layout(**PL, showlegend=False, yaxis=dict(title='# flagged', gridcolor='#1e293b'))
        st.plotly_chart(fig3, use_container_width=True)
    else:
        st.info("No fraud cases detected.")

# ── Root Cause (matches HTML rc-grid) ────────────────────────────────────────
if len(fr):
    st.subheader("Root Cause of Fraud Signals")
    st.caption("Fraud-flagged companies only — worst year shown per company")
    worst = fr.loc[fr.groupby('Company')['M-Score'].idxmax()].sort_values('M-Score').head(12)
    for chunk in [worst.iloc[i:i+3] for i in range(0, len(worst), 3)]:
        for col, (_, row) in zip(st.columns(3), chunk.iterrows()):
            flags = [RC[f] for f in ['DSRI','GMI','AQI','SGI','DEPI','TATA'] if row[f]>TH[f]] or [RC['TATA']]
            with col:
                with st.container(border=True):
                    st.markdown(f"**{row['Company']}**")
                    st.caption(f"M-Score: `{row['M-Score']}`  ·  Risk: `{row['Fraud Risk %']}%`")
                    for flag in flags: st.markdown(f"- {flag}")
    st.divider()

# ── Results table (matches HTML full-results-table) ───────────────────────────
st.subheader("Full Results Table")
disp = df[['Company','Year','DSRI','GMI','AQI','SGI','DEPI','SGAI','LVGI','TATA','M-Score','Fraud Risk %','Verdict']].copy()
styled = (disp.style
    .map(lambda v:'color:#ef4444;font-weight:700' if v=='⚠ Fraud' else 'color:#10b981;font-weight:700', subset=['Verdict'])
    .map(lambda v:'color:#ef4444;font-weight:700' if v>-1.78 else('color:#f59e0b;font-weight:700' if v>-2.22 else 'color:#10b981'), subset=['M-Score'])
    .format({'Fraud Risk %':'{:.1f}%', 'M-Score':'{:.3f}', **{f:'{:.3f}' for f in F}}))
st.dataframe(styled, use_container_width=True, height=420)
st.download_button("⬇  Download Results CSV", disp.to_csv(index=False).encode(), "fraud_results.csv", "text/csv")

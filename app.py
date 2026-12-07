"""Local O5 delivery-promise workbench. Start with scripts/run_ui.ps1."""

from html import escape
import base64
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"src"))

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from f4_eta import ui_data as data

st.set_page_config(page_title="SHEIN AI Challenge · 履约承诺",page_icon="◈",layout="wide")
st.markdown(f"<style>{(ROOT/'ui/shein.css').read_text(encoding='utf-8')}</style>",unsafe_allow_html=True)


def html(text):
    st.markdown(text,unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def overview(token):
    return data.load_overview()


@st.cache_data(show_spinner=False)
def scores(token):
    return data.development_scores()


@st.cache_resource(show_spinner="正在读取已验收的预测结果…")
def predictions(token):
    return data.load_predictions()


@st.cache_resource(show_spinner="正在读取包裹时间信息…")
def dates(token):
    return data.test_times()


@st.cache_resource(show_spinner="正在加载冻结模型与校准器…")
def predictor(token):
    return data.FrozenPredictor()


def model_token():
    return data.signature([data.RUN/f for f in ("summary.json","verification.json","status.json","calibration/calibrator.json","model/model.json","model/encoder.json","model/q50.txt","model/q90.txt","model/q97.txt")])


def results():
    return predictions(data.signature([data.RUN/f for f in ("summary.json","predictions.csv","test_metadata.csv")]))


def navigate(page):
    st.session_state["page"]=page


def hero(kicker,title,description):
    html(f'<div class="hero"><div class="eyebrow">{escape(kicker)}</div><h1>{escape(title)}</h1><p>{escape(description)}</p></div>')


def section(title,sub=""):
    html(f'<div class="section-head">{escape(title)}</div><div class="section-sub">{escape(sub)}</div>')


def clean_chart(chart):
    return chart.configure_view(stroke=None).configure_axis(labelColor="#777777",titleColor="#777777",gridColor="#eeeeee",labelFontSize=11,titleFontSize=11).configure_legend(title=None,labelColor="#666666")


def friendly(frame):
    names={"pkg_no":"包裹编号","lgs_company_nm":"服务商","service_provider":"服务商","count":"包裹数量",
        "base_hours":"基础承诺 / 小时","offset_hours":"校准增加 / 小时","pred_hours":"最终承诺 / 小时","promise_deadline":"承诺送达截止时间",
        "mean_hours":"平均承诺 / 小时","min_hours":"最短承诺 / 小时","max_hours":"最长承诺 / 小时"}
    return frame.rename(columns=names)


def evidence(info):
    with st.expander("模型与验收说明",expanded=False):
        c1,c2=st.columns([1.5,1])
        with c1:
            st.markdown("**O5 · 成熟独立校准 v1**　参考时点：2026-09-21")
            st.caption("基模型与校准队列隔离。完整原生预测重放结果来自已完成的执行器验收；界面只读展示和推理，不训练模型。")
            st.write(f"校准重放 {info['receipt']['full_calibration_model_replay_rows']:,} 条 · 测试重放 {info['receipt']['full_test_model_and_calibrator_replay_rows']:,} 条")
            st.caption("未知测试 A 尚未获得；开发窗口已多次使用，开发分数不等于比赛最终分数。")
        with c2:
            st.download_button("下载验收回执",(data.RUN/"verification.json").read_bytes(),"o5_verification.json","application/json",key="proof_download")
            report=ROOT/"docs/RESULTS.md"
            if report.exists(): st.download_button("下载结果说明",report.read_bytes(),"O5_FINAL_ACCEPTANCE.md","text/markdown",key="report_download")
        st.caption("候选 SHA256："+info["receipt"]["submission_sha256"])


def dashboard(info):
    hero("GLOBAL FULFILLMENT / DELIVERY PROMISE","全球智能履约工作台","包裹级时效预测 · 服务商独立校准 · 完整预测验收")
    left,right=st.columns([3,1])
    with left: html('<span class="chip">● O5 最终预测已验收</span> &nbsp; <span class="chip amber">开发验证 ≠ 测试成绩</span>')
    with right: st.button("查询一个示例包裹 →",on_click=navigate,args=("包裹查询",),width="stretch")
    st.write("")
    cards=st.columns(4)
    cards[0].metric("开发平均 A · 越低越好","124.10",help="相对原 m14 的开发平均 A 改善 48.03%，不是测试分数。")
    cards[1].metric("已验收测试预测",f"{info['summary']['test_rows']:,}",help="全部包裹已通过完整模型与校准器重放。")
    cards[2].metric("平均承诺时效",f"{info['receipt']['prediction_contract']['mean_hours']:.2f} h",help="从支付时刻开始计算。")
    cards[3].metric("独立校准样本",f"{info['summary']['calibration_rows']:,}",help="整个校准队列与全部合格拟合键零交集。")
    st.write("")
    a,b=st.columns([1.8,1],gap="large")
    with a,st.container(border=True,key="score_panel"):
        section("每一步改进，都有实验依据","同一组两个开发窗口的平均 A；这些窗口已反复用于开发。")
        table=scores(data.signature([data.O5/"development_ranking.csv"]))
        chart=alt.Chart(table).mark_bar(cornerRadiusEnd=4,size=20).encode(
            x=alt.X("平均 A:Q",title=None,scale=alt.Scale(domain=[0,max(380,float(table['平均 A'].max())+25)])),
            y=alt.Y("方案:N",sort="-x",title=None,axis=alt.Axis(labelLimit=180)),
            color=alt.Color("类型:N",scale=alt.Scale(domain=["对照方案","当前方案"],range=["#d7ddda","#517666"]),legend=None),
            tooltip=["方案",alt.Tooltip("平均 A:Q",format=".2f")]).properties(height=285)
        st.altair_chart(clean_chart(chart),width="stretch")
        st.caption("最终测试集没有真实时效标签，因此不展示测试准确率或准时率。")
    with b,st.container(border=True,key="workflow_panel"):
        section("一份可验证的承诺","已冻结的模型与规则，无在线调参。")
        for i,title,desc in (("01","包裹级分位数预测","以决策时已知信息生成基础承诺"),("02","服务商成熟独立校准","用独立成熟队列调整风险偏移"),("03","完整预测重放验收","911,415 条测试预测逐位核对")):
            html(f'<div class="step"><div class="step-index">{i}</div><div><strong>{title}</strong><small>{desc}</small></div></div>')
        st.write("")
        st.button("上传文件，开始批量预测",type="primary",on_click=navigate,args=("批量预测",),width="stretch")
    evidence(info)


def choose_example(pkg):
    st.session_state["query_id"]=pkg
    st.session_state["lookup_id"]=pkg


def lookup(info):
    hero("PARCEL EXPLORER  /  包裹查询","看见一份承诺的形成。","查询已有测试包裹，查看基础承诺、服务商校准以及最终的承诺送达截止时间。")
    examples=pd.read_csv(data.RUN/"replay_inputs.csv",usecols=["pkg_no","lgs_company_nm"],dtype="string",nrows=6)
    with st.form("lookup_form"):
        a,b=st.columns([4,1],vertical_alignment="bottom")
        with a: query=st.text_input("包裹编号",placeholder="输入完整 pkg_no，或使用下方示例",key="query_id")
        with b: submitted=st.form_submit_button("查询承诺",type="primary",width="stretch")
    if submitted: st.session_state["lookup_id"]=query.strip()
    st.caption("快速体验")
    for col,i in zip(st.columns(3),(0,1,2)):
        col.button(f"示例 {i+1:02d} · {examples.iloc[i].lgs_company_nm}",on_click=choose_example,args=(str(examples.iloc[i].pkg_no),),key=f"example_{i}",width="stretch")
    pkg=st.session_state.get("lookup_id","")
    if not pkg:
        if submitted: st.warning("请输入包裹编号后查询。")
        else: st.info("选择一个示例，即可查看已验收的包裹承诺。")
        return
    index=results()
    if pkg not in index.index:
        st.warning("未找到该编号。请核对完整编号，或前往「批量预测」处理新包裹。")
        return
    row=index.loc[pkg]
    time_index=dates(data.signature([ROOT/"data/test_202609.csv"])) if (ROOT/"data/test_202609.csv").exists() else None
    deadline=None
    if time_index is not None and pkg in time_index.index:
        timing=time_index.loc[pkg]
        deadline=timing.pay_time+pd.to_timedelta(float(row.pred_hours),unit="h")
    caption=f"承诺送达截止时间　{deadline.strftime('%Y-%m-%d %H:%M:%S')}" if deadline is not None else "未提供支付时间，当前仅展示承诺小时数"
    html(f'<div class="result-banner"><div class="kicker">{escape(pkg)}　/　{escape(str(row.lgs_company_nm))}</div><div class="number">{row.pred_hours:.2f}<span>小时 · 最终承诺</span></div><div class="deadline">{caption}</div></div>')
    cards=st.columns(3)
    cards[0].metric("① 基础承诺",f"{row.base_hours:.2f} h")
    cards[1].metric("② 服务商校准",f"+ {row.offset_hours:.2f} h")
    cards[2].metric("③ 最终承诺",f"{row.pred_hours:.2f} h")
    html('<div class="note">承诺时效从支付时刻起算。这里展示的是模型给出的承诺截止时间，不是实际送达时间或送达概率。</div>')
    record=pd.DataFrame({"pkg_no":[pkg],"pred_hours":[float(row.pred_hours)]})
    st.download_button("下载这条预测",data.csv_bytes(record),"parcel_prediction.csv","text/csv",key="single_download")
    with st.expander("查看包裹时间信息"):
        if time_index is not None and pkg in time_index.index:
            st.write(f"支付时间：{timing.pay_time}　·　流入时间：{timing.issue_time}")
        st.write(f"决策时已流逝：{row.elapsed_hours:.2f} 小时")
        st.caption("查询直接读取已验收预测，不重新训练或修改模型。")


def batch_predict(info):
    hero("BATCH PREDICTION  /  批量预测","把承诺，带入你的包裹清单。","上传决策时已知的包裹信息，使用冻结的 O5 模型完成预测，并下载标准结果文件。")
    a,b=st.columns([2,1],gap="large")
    with b,st.container(border=True):
        section("开始之前","先使用模板体验完整流程。")
        template=data.example_input()
        st.download_button("下载 CSV 输入模板",data.csv_bytes(template),"promise_input_template.csv","text/csv",width="stretch",key="template_download")
        st.button("载入 8 条示例数据",on_click=lambda:st.session_state.update(batch_example=True),width="stretch",key="load_batch_example")
        st.caption("UTF-8 CSV · 单次最多 10,000 条 / 20 MB。上传内容只在当前会话内处理，不写入原始数据或提交文件。")
        st.caption("模型参考时点：2026-09-21。用于该时点及以后的流入决策。")
    with a:
        upload=st.file_uploader("上传包裹 CSV",type=["csv"],key="batch_file",help="支持模板的 20 列输入或官方 23 列测试格式。不要上传签收时间、标签等事后信息。")
        content=upload.getvalue() if upload is not None else data.csv_bytes(template) if st.session_state.get("batch_example") else None
        if upload is None and content is not None:
            st.caption("当前使用示例数据。上传文件后会自动切换到你的数据。")
            if st.button("清除示例",key="clear_example"):
                st.session_state.pop("batch_example",None); st.session_state.pop("batch_result",None); st.rerun()
        if content is None:
            st.info("拖入 CSV，或点击右侧「载入 8 条示例数据」。")
        else:
            checked=data.validate_upload(content)
            if st.session_state.get("batch_digest")!=checked.digest:
                st.session_state.pop("batch_result",None)
                st.session_state["batch_digest"]=checked.digest
            for error in checked.errors: st.error(error)
            for warning in checked.warnings: st.warning(warning)
            if checked.frame is not None:
                st.success(f"输入检查通过 · {len(checked.frame):,} 条唯一包裹")
                st.dataframe(friendly(checked.frame[["pkg_no","lgs_company_nm","pay_time","issue_time"]].head(6)),hide_index=True,width="stretch")
                if st.button("开始预测",type="primary",key="predict_batch",width="stretch"):
                    try:
                        engine=predictor(model_token())
                        bar=st.progress(0,text="正在生成基础承诺并应用冻结校准…")
                        output,diagnostic=engine.predict(checked.frame,progress=lambda v:bar.progress(v,text=f"预测进度 {v:.0%}"))
                        st.session_state["batch_result"]=(output,diagnostic)
                        bar.empty()
                    except (data.UIDataError,ValueError,OSError) as exc:
                        st.error(f"预测未完成：{exc}")
    if content is not None and "batch_result" in st.session_state:
        output,diagnostic=st.session_state["batch_result"]
        section("预测已完成","展示保留两位小数；下载文件保留原始预测精度。")
        cards=st.columns(3)
        cards[0].metric("生成承诺",f"{len(output):,} 条")
        cards[1].metric("平均承诺",f"{output.pred_hours.mean():.2f} h")
        cards[2].metric("未知服务商全局回退",f"{diagnostic['global_fallback_rows']:,} 条")
        columns={c:st.column_config.NumberColumn(format="%.2f") for c in ("基础承诺 / 小时","校准增加 / 小时","最终承诺 / 小时")}
        st.dataframe(friendly(output.head(100)),hide_index=True,width="stretch",column_config=columns)
        c1,c2=st.columns(2)
        c1.download_button("下载标准预测 CSV",data.csv_bytes(output[["pkg_no","pred_hours"]]),"promise_predictions.csv","text/csv",type="primary",key="batch_download",width="stretch")
        c2.download_button("下载承诺明细",data.csv_bytes(output),"promise_details.csv","text/csv",key="detail_download",width="stretch")
        if diagnostic["global_fallback_rows"]: st.info("部分服务商不在独立校准队列中，已按冻结的全局规则回退。")
        with st.expander("输入类别处理说明"):
            unknown={k:v for k,v in diagnostic["unknown_categories"].items() if v}
            st.write("未见过的类别按冻结编码器处理，不更新模型或词典。")
            if unknown: st.dataframe(pd.DataFrame(list(unknown.items()),columns=["字段","未知类别行数"]),hide_index=True)
            else: st.caption("本批次没有未知类别。")
    with st.expander("必需字段与输入规则"):
        st.caption("必须包含以下列；支持官方测试格式中的附加决策字段。签收时间、实际时效标签和其他事后事件不允许上传。")
        st.code(", ".join(data.INPUT_COLUMNS),language=None)
        st.caption("时间格式 YYYY-MM-DD HH:MM:SS；流入不得早于支付。包裹编号必须唯一，服务商不能为空。缺失或非正数的重量/商品件数沿用冻结的训练中位数回退，并保留非法值特征。")


def service_analysis(info):
    hero("PROVIDER INTELLIGENCE  /  服务商分析","看清差异，再理解承诺。","分别观察测试预测分布与历史开发风险，避免用没有真实标签的预测估计业务达标率。")
    mode=st.radio("分析范围",["测试预测分布","开发窗口风险"],horizontal=True,key="service_mode")
    if mode=="测试预测分布":
        providers=info["providers"]
        selected=st.selectbox("选择服务商",["全部服务商",*providers.service_provider.tolist()],key="provider_filter")
        if selected=="全部服务商":
            c1,c2=st.columns([1.7,1],gap="large")
            with c1,st.container(border=True):
                section("服务商平均承诺","测试预测分布，不代表服务商实际准时率。")
                chart=alt.Chart(providers).mark_bar(cornerRadiusEnd=1,size=20,color="#7c978b").encode(x=alt.X("mean_hours:Q",title="平均承诺 / 小时"),y=alt.Y("service_provider:N",sort="-x",title=None),tooltip=["service_provider",alt.Tooltip("mean_hours:Q",format=".2f"),"count"]).properties(height=290)
                st.altair_chart(clean_chart(chart),width="stretch")
            with c2,st.container(border=True):
                section("独立校准偏移","固定配方产生的最终偏移，单位：小时。")
                offsets=pd.DataFrame([{"服务商":k,"偏移 / 小时":v["offset_hours"]} for k,v in info["calibrator"]["providers"].items()])
                st.dataframe(offsets,hide_index=True,width="stretch",column_config={"偏移 / 小时":st.column_config.NumberColumn(format="%.2f")})
            st.dataframe(friendly(providers[["service_provider","count","mean_hours","min_hours","max_hours"]]),hide_index=True,width="stretch")
        else:
            row=providers[providers.service_provider.eq(selected)].iloc[0]
            offset=info["calibrator"]["providers"][selected]["offset_hours"]
            c=st.columns(3)
            c[0].metric("预测包裹",f"{row['count']:,}")
            c[1].metric("平均承诺",f"{row.mean_hours:.2f} h")
            c[2].metric("固定校准偏移",f"+ {offset:.2f} h")
            with st.container(border=True):
                section(f"{selected} · 承诺时效分布","仅展示该服务商的测试预测。")
                frame=results()
                values=frame.loc[frame.lgs_company_nm.eq(selected),"pred_hours"].to_numpy()
                count,edges=np.histogram(values,bins=28)
                bins=pd.DataFrame({"起始小时":edges[:-1],"结束小时":edges[1:],"包裹数量":count})
                chart=alt.Chart(bins).mark_bar(color="#547b6b").encode(x=alt.X("起始小时:Q",title="承诺 / 小时"),x2="结束小时:Q",y=alt.Y("包裹数量:Q",title=None),tooltip=[alt.Tooltip("起始小时:Q",format=".1f"),alt.Tooltip("结束小时:Q",format=".1f"),"包裹数量"]).properties(height=285)
                st.altair_chart(clean_chart(chart),width="stretch")
    else:
        st.info("以下仅为已反复用于开发的历史窗口表现，不是最终模型的测试指标，也不是新增独立验收。")
        frame=data.development_services()
        if frame.empty: st.warning("未找到本地开发窗口指标文件。"); return
        fold=st.selectbox("开发窗口",["rolling_1","rolling_2"],format_func=lambda w:"窗口 1 · 09/01—09/08" if w=="rolling_1" else "窗口 2 · 09/08—09/15",key="dev_fold")
        frame=frame[frame.window.eq(fold)]
        c=st.columns(3)
        c[0].metric("参与评估的服务商",f"{len(frame)} 家")
        c[1].metric("准时率未达 90%",f"{int((frame.on_time_rate<.9).sum())} 家")
        c[2].metric("严重超时率高于 3%",f"{int((frame.severe_rate>.03).sum())} 家")
        for col,field,title,target in zip(st.columns(2),("on_time_rate","severe_rate"),("准时率","严重超时率"),(.9,.03)):
            with col,st.container(border=True):
                section(title,"绿色为达标，暖金色为未达标；虚线为评分目标。")
                meets_target=alt.datum[field]>=target if field=="on_time_rate" else alt.datum[field]<=target
                bar=alt.Chart(frame).mark_bar().encode(x=alt.X("service_provider:N",title=None,axis=alt.Axis(labelAngle=-30)),y=alt.Y(f"{field}:Q",title=None,axis=alt.Axis(format=".0%")),color=alt.condition(meets_target,alt.value("#7d9d8c"),alt.value("#b49665")),tooltip=["service_provider",alt.Tooltip(f"{field}:Q",format=".2%"),"count"])
                rule=alt.Chart(pd.DataFrame({"目标":[target]})).mark_rule(color="#8b682d",strokeDash=[5,4]).encode(y="目标:Q")
                st.altair_chart(clean_chart((bar+rule).properties(height=240)),width="stretch")
        st.caption("即使开发 A 改善，仍有服务商尾部风险未达标；界面不将目标阈值表述为已保证的服务水平。")


def main():
    logo=base64.b64encode((ROOT/"ui/assets/shein-logo.svg").read_bytes()).decode("ascii")
    html(f'<header class="brandbar"><img src="data:image/svg+xml;base64,{logo}" alt="SHEIN" class="shein-logo"><div class="brandbar-title">AI CHALLENGE <span>/</span> F4<div>全球智能履约 · 承诺预测</div></div><div class="demo-tag">参赛演示<span>LOCAL WORKBENCH</span></div></header>')
    page=st.radio("导航",["结果总览","包裹查询","批量预测","服务商分析"],key="page",label_visibility="collapsed",horizontal=True,width="stretch")
    try:
        info=overview(data.signature([data.RUN/f for f in ("summary.json","status.json","verification.json","provider_predictions.csv","calibration/calibrator.json","inference_diagnostics.json")]))
        {"结果总览":dashboard,"包裹查询":lookup,"批量预测":batch_predict,"服务商分析":service_analysis}[page](info)
    except data.UIDataError as exc:
        hero("LOCAL ARTIFACTS","准备好本地成果，即可开始。","界面使用已验收的模型与结果，不自动训练或生成替代数据。")
        st.error(str(exc))
        st.code("artifacts/runs/o5_final_m14_mature21_v1/\n  summary.json · verification.json · model/ · calibration/",language=None)
        st.caption("完整准备步骤见 docs/UI_GUIDE.md。")
    html('<div class="footer">SHEIN AI CHALLENGE / F4 参赛演示　·　模型参考时点 2026.09.21　·　测试 A 待赛事评测</div>')


main()

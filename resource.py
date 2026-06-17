import streamlit as st
import numpy as np
import plotly.express as px
from sklearn.cluster import KMeans
import statsmodels

def generate_knowledge(df, dimensao, medida):
    df['Valor em Relacao a Media'] = df[medida] - df[medida].mean()
    media = df[medida].mean()
    if len(df[dimensao]) <= 6:
        df['classificacao'] = df[medida].apply(
            lambda x : 'acima da média' if x > media else 'abaixo da media'
        )
        li, ls, fl, fu = 0, 0, 0, 0
    else:
        q1 = df[medida].quantile(0.25)
        q3 = df[medida].quantile(0.75)
        li = media - (1.96 * df[medida].std() / np.sqrt(len(df[medida])))
        ls = media + (1.96 * df[medida].std() / np.sqrt(len(df[medida])))
        fl = q1 - ((q3 - q1) * 1.5)
        fu = q3 + ((q3 - q1) * 1.5)
        df['classificacao'] = df[medida].apply(
            lambda x : 'outlier maximo' if x > fu else (
                'outlier minimo' if x < fl else (
                    'acima da media' if x > ls else (
                        'abaixo da media' if x < li else 'na media'
                    )
                )
            )
        )
    return df, li, ls, fl, fu

def visualiza_tabela(df):
    colunas_numericas = [
        col for col in df.columns if (
            (df[col].dtype == 'int64' or df[col].dtype == 'float64') & (col not in ['ano', 'mes', 'dia'])
        )
    ]
    colunas_categoricas = [
        col for col in df.columns if (
             (df[col].dtype != 'int64' and df[col].dtype != 'float64') | (col in ['ano', 'mes', 'dia'])
        )
    ]
    if len(colunas_categoricas) > 0 and len(colunas_numericas) == 0:
        st.dataframe(df)
    elif len(colunas_categoricas) == 1 and len(colunas_numericas) == 1:
        df, li, ls, fl, fu = generate_knowledge(df, colunas_categoricas[0], colunas_numericas[0])
        if colunas_categoricas[0] in ['ano', 'mes', 'dia']  or str(colunas_categoricas[0]).startswith('data'):
            tabs = st.tabs(['Linhas Simples', 'Linhas com Média', 'Linhas com Classe', 'Linhas com Tendencia'])
            with tabs[0]:
                cols = st.columns(2)
                cols[0].plotly_chart(px.line(df, x=colunas_categoricas[0], y=colunas_numericas[0]))
            with tabs[1]:
                fig = px.line(df, x=colunas_categoricas[0], y=colunas_numericas[0])
                fig.add_hline(y=df[colunas_numericas[0]].mean(), annotation_text="Média", annotation_position="top right")
                cols = st.columns(2)
                cols[0].plotly_chart(fig)
            with tabs[2]:
                if (li == 0) & (ls == 0) & (fl == 0) & (fu == 0):
                    colors = ["red", "green"]
                    tags = ["abaixo da media", "acima da media"]
                    intervals = [
                        [0, df[colunas_numericas[0]].mean()],
                        [df[colunas_numericas[0]].mean(), df[colunas_numericas[0]].max()]
                    ]
                    fig = px.line(df, x=colunas_categoricas[0], y=colunas_numericas[0])
                    for i in range(0,2):
                        fig.add_hrect(
                            y0=intervals[i][0], y1=intervals[i][1], line_width=1, fillcolor=colors[i],
                            opacity=0.5, layer='below', annotation_text=tags[i], annotation_position="top right",
                            annotation_font_size=14, annotation_font_color="black"
                        )
                    fig.update_xaxes(showgrid=False)
                    fig.update_yaxes(showgrid=False)
                    cols = st.columns(2)
                    cols[0].plotly_chart(fig)
                else:
                    colors = ["red", "orange", "yellow", "green", "black"]
                    tags = ["outlier", "abaixo", "na media", "acima", "outlier"]
                    if df[colunas_numericas[0]].min() < 0:
                        intervals = [
                            [df[colunas_numericas[0]].min(), fl], [fl, li], [li, ls], [ls, fu],
                            [fu, df[colunas_numericas[0]].max()]
                        ]
                    else:
                        if fl < 0:
                            intervals = [[0, fl], [0, li], [li, ls], [ls, fu], [fu, df[colunas_numericas[0]].max()]]
                        else:
                            intervals = [[0, fl], [fl, li], [li, ls], [ls, fu], [fu, df[colunas_numericas[0]].max()]]
                    fig = px.line(df, x=colunas_categoricas[0], y=colunas_numericas[0])
                    if fl < 0:
                        for i in range(1,5):
                            if intervals[i][0] < intervals[i][1]:
                                fig.add_hrect(
                                    y0=intervals[i][0], y1=intervals[i][1], line_width=1, fillcolor=colors[i],
                                    opacity=0.5, layer='below', annotation_text=tags[i],
                                    annotation_position="top right",
                                    annotation_font_size=14, annotation_font_color="black"
                                )
                    else:
                        for i in range(0, 5):
                            if intervals[i][0] < intervals[i][1]:
                                fig.add_hrect(
                                    y0=intervals[i][0], y1=intervals[i][1], line_width=1, fillcolor=colors[i],
                                    opacity=0.5, layer='below', annotation_text=tags[i], annotation_position="top right",
                                    annotation_font_size=14, annotation_font_color="black"
                                )
                    fig.update_xaxes(showgrid=False)
                    fig.update_yaxes(showgrid=False)
                    cols = st.columns(2)
                    cols[0].plotly_chart(fig)
            with tabs[3]:
                cols = st.columns(2)
                cols[0].plotly_chart(px.scatter(df, x=colunas_categoricas[0], y=colunas_numericas[0], trendline="ols"))
        else:
            tabs = st.tabs(['Coluna Vertical', 'Coluna Horizontal', 'Setor', 'Radar'])
            with tabs[0]:
                guides = st.tabs(['Colunas Simples', 'Colunas com Média', 'Colunas por Média', 'Colunas com Cores', 'Colunas com Classe'])
                with guides[0]:
                    cols = st.columns(2)
                    cols[0].plotly_chart(px.bar(df, x=colunas_categoricas[0], y=colunas_numericas[0]))
                with guides[1]:
                    fig = px.bar(df, x=colunas_categoricas[0], y=colunas_numericas[0])
                    fig.add_hline(y=df[colunas_numericas[0]].mean(), annotation_text="Média", annotation_position="top right")
                    cols = st.columns(2)
                    cols[0].plotly_chart(fig)
                with guides[2]:
                    cols = st.columns(2)
                    cols[0].plotly_chart(px.bar(df, x=colunas_categoricas[0], y=['Valor em Relacao a Media']))
                with guides[3]:
                    cols = st.columns(2)
                    cols[0].plotly_chart(
                        px.bar(df, x=colunas_categoricas[0], y=colunas_numericas[0], color='classificacao',
                            color_discrete_map={"outlier maximo": "blue", "acima da media": "green",
                                "na media": "yellow", "abaixo da media": "orange", "outlier minimo": "red"})
                    )
                with guides[4]:
                    if (li == 0) & (ls == 0) & (fl == 0) & (fu == 0):
                        colors = ["red", "green"]
                        tags = ["abaixo da media", "acima da media"]
                        intervals = [
                            [0, df[colunas_numericas[0]].mean()],
                            [df[colunas_numericas[0]].mean(), df[colunas_numericas[0]].max()]
                        ]
                        fig = px.bar(df, x=colunas_categoricas[0], y=colunas_numericas[0])
                        for i in range(0, 2):
                            fig.add_hrect(
                                y0=intervals[i][0], y1=intervals[i][1], line_width=1, fillcolor=colors[i],
                                opacity=0.5, layer='below', annotation_text=tags[i], annotation_position="top right",
                                annotation_font_size=14, annotation_font_color="black"
                            )
                        fig.update_xaxes(showgrid=False)
                        fig.update_yaxes(showgrid=False)
                        cols = st.columns(2)
                        cols[0].plotly_chart(fig)
                    else:
                        colors = ["red", "orange", "yellow", "green", "black"]
                        tags = ["outlier maximo", "acima da media", "na media", "abaixo da media", "outlier minimo"]
                        if df[colunas_numericas[0]].min() < 0:
                            intervals = [
                                [df[colunas_numericas[0]].min(), fl],
                                [fl, li], [li, ls], [ls, fu], [fu, df[colunas_numericas[0]].max()]
                            ]
                        else:
                            if fl < 0:
                                intervals = [[0, fl], [0, li], [li, ls], [ls, fu], [fu, df[colunas_numericas[0]].max()]]
                            else:
                                intervals = [[0, fl],  [fl, li], [li, ls], [ls, fu], [fu, df[colunas_numericas[0]].max()]]
                        fig = px.bar(df, x=colunas_categoricas[0], y=colunas_numericas[0])
                        for i in range(0,5):
                            if intervals[i][0] < intervals[i][1]:
                                fig.add_hrect(
                                    y0=intervals[i][0], y1=intervals[i][1], line_width=1, fillcolor=colors[i],
                                    opacity=0.5, layer='below', annotation_text=tags[i], annotation_position="bottom right",
                                    annotation_font_size=14, annotation_font_color="black"
                                )
                        fig.update_xaxes(showgrid=False)
                        fig.update_yaxes(showgrid=False)
                        cols = st.columns(2)
                        cols[0].plotly_chart(fig)
            with tabs[1]:
                guides = st.tabs(['Colunas Simples', 'Colunas com Média', 'Colunas por Média', 'Colunas com Cores', 'Colunas com Classe'])
                with guides[0]:
                    cols = st.columns(2)
                    cols[0].plotly_chart(px.bar(df, y=colunas_categoricas[0], x=colunas_numericas[0]))
                with guides[1]:
                    fig = px.bar(df, y=colunas_categoricas[0], x=colunas_numericas[0])
                    fig.add_vline(x=df[colunas_numericas[0]].mean(), annotation_text="Média", annotation_position="top right")
                    cols = st.columns(2)
                    cols[0].plotly_chart(fig)
                with guides[2]:
                    cols = st.columns(2)
                    cols[0].plotly_chart(px.bar(df, y=colunas_categoricas[0], x='Valor em Relacao a Media'))
                with guides[3]:
                    cols = st.columns(2)
                    cols[0].plotly_chart(px.bar(df, y=colunas_categoricas[0], x=colunas_numericas[0], color='classificacao',
                            color_discrete_map={"outlier maximo": "blue", "acima da media": "green",
                                "na media": "yellow", "abaixo da media": "orange", "outlier minimo": "red"}))
                with guides[4]:
                    if (li == 0) & (ls == 0) & (fl == 0) & (fu == 0):
                        colors = ["red", "green"]
                        tags = ["abaixo da media", "acima da media"]
                        intervals = [
                            [0, df[colunas_numericas[0]].mean()],
                            [df[colunas_numericas[0]].mean(), df[colunas_numericas[0]].max()]
                        ]
                        fig = px.bar(df, y=colunas_categoricas[0], x=colunas_numericas[0])
                        for i in range(0, 2):
                            fig.add_vrect(
                                x0=intervals[i][0], x1=intervals[i][1], line_width=1, fillcolor=colors[i],
                                opacity=0.5, layer='below', annotation_text=tags[i], annotation_position="top right",
                                annotation_font_size=14, annotation_font_color="black"
                            )
                        fig.update_xaxes(showgrid=False)
                        fig.update_yaxes(showgrid=False)
                        cols = st.columns(2)
                        cols[0].plotly_chart(fig)
                    else:
                        colors = ["red", "orange", "yellow", "green", "black"]
                        tags = ["outlier", "abaixo", "na media", "acima", "outlier"]
                        if df[colunas_numericas[0]].min() < 0:
                            intervals = [
                                [df[colunas_numericas[0]].min(), fl],
                                [fl, li], [li, ls], [ls, fu], [fu, df[colunas_numericas[0]].max()]]
                        else:
                            if fl < 0:
                                intervals = [[0, fl], [0, li], [li, ls], [ls, fu], [fu, df[colunas_numericas[0]].max()]]
                            else:
                                intervals = [[0, fl], [fl, li], [li, ls], [ls, fu], [fu, df[colunas_numericas[0]].max()]]
                        fig = px.bar(df, y=colunas_categoricas[0], x=colunas_numericas[0])
                        for i in range(0,5):
                            if intervals[i][0] < intervals[i][1]:
                                fig.add_vrect(
                                    x0=intervals[i][0], x1=intervals[i][1], line_width=1, fillcolor=colors[i],
                                    opacity=0.5, layer='below', annotation_text=tags[i], annotation_position="top right",
                                    annotation_font_size=14, annotation_font_color="black"
                                )
                        fig.update_xaxes(showgrid=False)
                        fig.update_yaxes(showgrid=False)
                        cols = st.columns(2)
                        cols[0].plotly_chart(fig)
            with tabs[2]:
                guides = st.tabs(['Pizza', 'Rosca'])
                with guides[0]:
                    cols = st.columns(2)
                    cols[0].plotly_chart(px.pie(df, names=colunas_categoricas[0], values=colunas_numericas[0]))
                with guides[1]:
                    cols = st.columns(2)
                    cols[0].plotly_chart(px.pie(df, names=colunas_categoricas[0], values=colunas_numericas[0], hole=.5))
            with tabs[3]:
                fig = px.line_polar(df, r=colunas_numericas[0], theta=colunas_categoricas[0], line_close=True)
                fig.update_traces(fill='toself')
                cols = st.columns(2)
                cols[0].plotly_chart(fig)
    elif len(colunas_categoricas) == 1 and len(colunas_numericas) > 1:
        if colunas_categoricas[0] in ['ano', 'mes', 'dia']:
            cols = st.columns(2)
            cols[0].plotly_chart(px.line(df, x=colunas_categoricas[0], y=colunas_numericas))
        else:
            tabs = st.tabs(["Colunas Verticais", "Colunas Horizontais", "Dispersão", "Radar"])
            with tabs[0]:
                guides = st.tabs(["Colunas com Séries", "Colunas por Séries", "Colunas Agrupadas"])
                with guides[0]:
                    cols = st.columns(2)
                    cols[0].plotly_chart(px.bar(df, x=colunas_categoricas[0], y=colunas_numericas))
                with guides[1]:
                    cols = st.columns(len(colunas_numericas))
                    c = 0
                    for coluna in colunas_numericas:
                        cols[c].plotly_chart(px.bar(df, x=colunas_categoricas[0], y=coluna))
                        c += 1
                with guides[2]:
                    cols = st.columns(2)
                    cols[0].plotly_chart(px.bar(df, x=colunas_categoricas[0], y=colunas_numericas, barmode='group'))
            with tabs[1]:
                guides = st.tabs(["Colunas com Séries", "Colunas por Séries", "Colunas Agrupadas"])
                with guides[0]:
                    cols = st.columns(2)
                    cols[0].plotly_chart(px.bar(df, y=colunas_categoricas[0], x=colunas_numericas))
                with guides[1]:
                    cols = st.columns(len(colunas_numericas))
                    c = 0
                    for coluna in colunas_numericas:
                        cols[c].plotly_chart(px.bar(df, y=colunas_categoricas[0], x=coluna))
                        c += 1
                with guides[2]:
                    cols = st.columns(2)
                    cols[0].plotly_chart(px.bar(df, y=colunas_categoricas[0], x=colunas_numericas, barmode='group'))
            with tabs[2]:
                guides = st.tabs(["Pontos", "Bolhas", "Grupos", "Tendencias"])
                with guides[0]:
                    cols = st.columns(2)
                    cols[0].plotly_chart(
                        px.scatter(df, x=colunas_numericas[0], y=colunas_numericas[1],
                            color=colunas_categoricas[0], symbol=colunas_categoricas[0]))
                with guides[1]:
                    cols = st.columns(2)
                    cols[0].plotly_chart(
                        px.scatter(df, x=colunas_numericas[0], y=colunas_numericas[1],
                            color=colunas_categoricas[0], size=colunas_numericas[0]))
                with guides[2]:
                    dfk = df.copy()
                    kmeans = KMeans(n_clusters=3, random_state=0, n_init="auto").fit(dfk[colunas_numericas])
                    dfk['cluster'] = kmeans.labels_ + 1
                    dfk['cluster'] = dfk['cluster'].astype(str)
                    fig = px.scatter(dfk, x=colunas_numericas[0], y=colunas_numericas[1], color='cluster',
                        color_discrete_sequence=["red", "orange", "green"], symbol=colunas_categoricas[0],
                        size=colunas_numericas[0])
                    fig.update_layout(scattermode="group")
                    cols = st.columns(2)
                    cols[0].plotly_chart(fig)
                with guides[3]:
                    cols = st.columns(2)
                    cols[0].plotly_chart(px.scatter(df, x=colunas_numericas[0], y=colunas_numericas[1], trendline="ols"))
            with tabs[3]:
                cols = st.columns(len(colunas_numericas))
                c = 0
                for coluna in colunas_numericas:
                    fig = px.line_polar(df, r=coluna, theta=colunas_categoricas[0], line_close=True)
                    fig.update_traces(fill='toself')
                    cols[c].plotly_chart(fig)
                    c += 1
    elif len(colunas_categoricas) > 1  and len(colunas_numericas) == 1:
        tabs = st.tabs(["Mapa de Árvore", "Pizza com Hierarquias", "Ciclos", "Colunas Verticais Agrupadas",
                "Colunas Horizontais Agrupadas", "Radar"])
        with tabs[0]:
            fig = px.treemap(df, path=colunas_categoricas, values=colunas_numericas[0], color=colunas_categoricas[0])
            fig.update_traces(textinfo='label+value')
            cols = st.columns(2)
            cols[0].plotly_chart(fig)
        with tabs[1]:
            fig = px.sunburst(df, path=colunas_categoricas, values=colunas_numericas[0], color=colunas_categoricas[0])
            fig.update_traces(textinfo='label+value')
            cols = st.columns(2)
            cols[0].plotly_chart(fig)
        with (tabs[2]):
            fig = px.icicle(df, path=colunas_categoricas, values=colunas_numericas[0], color=colunas_categoricas[0])
            fig.update_traces(textinfo='label+value')
            cols = st.columns(2)
            cols[0].plotly_chart(fig)
        with tabs[3]:
            cols = st.columns(2)
            cols[0].plotly_chart(px.bar(df, x=colunas_categoricas[0], y=colunas_numericas,
                    color=colunas_categoricas[1], barmode='group'))
        with (tabs[4]):
            cols = st.columns(2)
            cols[0].plotly_chart(px.bar(df, y=colunas_categoricas[0], x=colunas_numericas,
                    color=colunas_categoricas[1], barmode='group'))
        with tabs[5]:
            fig = px.line_polar(df, r=colunas_numericas[0], theta=colunas_categoricas[0],
                color=colunas_categoricas[1], line_close=True)
            cols = st.columns(2)
            cols[0].plotly_chart(fig)
    elif len(colunas_categoricas) > 1 and len(colunas_numericas) > 1:
        tabs = st.tabs(["Mapa de Árvore por Séries", "Pizza com Hierarquias por Séries", "Ciclo por Series"])
        with tabs[0]:
            cols = st.columns(len(colunas_numericas))
            c = 0
            for coluna in colunas_numericas:
                fig = px.treemap(df, path=colunas_categoricas, values=colunas_numericas[0],
                    color=colunas_categoricas[0], title=coluna.upper())
                fig.update_traces(textinfo='label+value')
                cols[c].plotly_chart(fig)
                c += 1
        with tabs[1]:
            cols = st.columns(len(colunas_numericas))
            c = 0
            for coluna in colunas_numericas:
                fig = px.sunburst(df, path=colunas_categoricas, values=colunas_numericas[0],
                    color=colunas_categoricas[0], title=coluna.upper())
                fig.update_traces(textinfo='label+value')
                cols[c].plotly_chart(fig)
                c += 1
        with tabs[2]:
            cols = st.columns(len(colunas_numericas))
            c = 0
            for coluna in colunas_numericas:
                fig = px.icicle(df, path=colunas_categoricas, values=colunas_numericas[0],
                    color=colunas_categoricas[0], title=coluna.upper())
                fig.update_traces(textinfo='label+value')
                cols[c].plotly_chart(fig)
                c += 1

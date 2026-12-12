"""Interactive, explicitly retrieval-based experiments on frozen embeddings."""
import numpy as np
import pandas as pd
import streamlit as st
import uuid
from music_genome.settings import CACHE, AUDIO_ENABLED
from music_genome.dataset import file_hash
from music_genome.ui.song_picker import pick_song
from . import experiments, semantic
from .charts import plot
from .timeline_player import render as render_timeline
from .recording_table import render as recording_table


@st.cache_data(show_spinner=False,max_entries=8)
def audio_preview(tracks):
    return experiments.montage_with_timeline(tracks)


def bank_for(result, matrix):
    path=CACHE/'analysis/clap_text_bank.npz'
    if not path.exists() or file_hash(path)!=result['semantic']['bank_sha256']:
        raise ValueError('Run scripts/analyse_experiments.py to prepare a matching text bank.')
    with np.load(path,allow_pickle=False) as bank:
        vectors=bank['vectors']
        if str(bank['feature_sha256'])!=result['feature_sha256'] or vectors.shape[1]!=matrix.shape[1] or not np.isfinite(vectors).all():
            raise ValueError('Text bank and reference audio space differ.')
        return dict(zip(bank['prompts'].tolist(),vectors))


def math_details(kind,curve=None):
    with st.expander('How the math works'):
        st.markdown('**Cosine similarity.** First give each embedding unit length. For unit vectors, cosine similarity is the dot product: 1 means the same direction, 0 perpendicular, and −1 opposite. The score measures location in this model’s space.')
        st.latex(r"\operatorname{cos}(u,v)=\frac{u^\top v}{\|u\|_2\|v\|_2}")
        if kind=='navigation':
            st.markdown('**Make a route.** For each pair of chosen songs A and B, mix their embeddings at evenly spaced weights t from 0 to 1, then normalise. With five steps, t is 0, ¼, ½, ¾ and 1. For each middle target choose the unused library song with the greatest cosine. Keep waypoints exactly; repeat for later pairs. Selection is greedy, one step at a time.')
            st.latex(r"z(t)=\frac{(1-t)z_A+t z_B}{\|(1-t)z_A+t z_B\|_2},\quad i^*(t)=\arg\max_{i\;\mathrm{unused}} z_i^\top z(t)")
            st.markdown('**Read the table.** “Fit to interpolated target” is the selected song’s cosine to z(t). The start/end columns compare it with the first/last waypoint. A high fit means the library contains a close vector match; it does not guarantee a musically seamless change.')
            st.markdown('**Random control.** Keep the same first/last songs and number of steps; sample distinct middle songs uniformly using the displayed seed. Use identical excerpt and fade settings for both routes. Interior user waypoints are not forced into the random route.')
            if curve is not None:
                long=pd.DataFrame(curve).melt('Step',var_name='Metric',value_name='Cosine')
                plot(long,'Step:Q','Cosine:Q','Step along ordered bridge','Cosine similarity (−1 to 1)',color='Metric:N')
        else:
            st.markdown('**Make a direction.** Encode both descriptions with CLAP, subtract source text from target text, and normalise the difference. Add strength λ times that direction to the source song, normalise, then retrieve the closest songs, excluding the source. At λ=0 this is ordinary audio retrieval. Forward uses the displayed source → target prompts. Reverse swaps them, making d exactly its negative. For Acoustic → electronic, reversing favours acoustic relative to electronic.')
            st.latex(r"d=\frac{t_{\mathrm{target}}-t_{\mathrm{source}}}{\|t_{\mathrm{target}}-t_{\mathrm{source}}\|_2},\quad q=\frac{z_{\mathrm{song}}+\lambda d}{\|z_{\mathrm{song}}+\lambda d\|_2}")
            st.markdown('Larger strength gives the text direction more influence. These vector operations express an exploratory retrieval preference; listening helps assess whether that preference is musically useful.')
        st.markdown('**Crossfade.** In an overlap of duration F (normally 0.5 seconds), w runs from 0 to 1. The old excerpt fades out while the next fades in. This is a linear amplitude mix, not a perceived-loudness scale. The timeline uses the audio’s currentTime and the same sample-derived overlap boundaries.')
        st.latex(r"y(\tau)=(1-w)x_A(\tau)+w x_B(\tau),\quad w=\tau/F,\quad 0\leq\tau\leq F")


def navigation(explorer, name, result):
    matrix,config=explorer.feature_store(name)
    ids=config.get('track_ids',explorer.ids)
    with st.expander('Song waypoints and route controls', expanded=True):
        st.subheader('Build a listening bridge between songs',help='Choose 2–4 ordered waypoints. For every adjacent pair, form z(t)=L2_normalise((1−t)za+t zb). Each intermediate target retrieves the closest unused recording by cosine; endpoints are kept exactly. This is a SMOTE-like vector interpolation followed by retrieval. A high target-fit score means a nearby library vector exists; it does not prove a perceptually smooth transition. Changing waypoint order changes the path.')
        def randomize_waypoints():
            """Choose a fresh route and stop previews belonging to the previous route."""
            key = name + '_waypoints'
            count = max(2, len(st.session_state.get(key, [])))
            st.session_state[key] = np.random.default_rng().choice(ids, count, replace=False).tolist()
            st.session_state.pop(name + '_bridge', None)
            st.session_state._playback_epoch = uuid.uuid4().hex

        st.button('Pick random waypoints', key=name+'_random_waypoints', on_click=randomize_waypoints,
                  help='Choose new songs for the route, keeping the number of waypoints. Then build the bridge.')
        choices=pick_song(explorer,'Ordered song waypoints',name+'_waypoints',ids=ids,multiple=True,default=[ids[0],ids[-1]])
        if choices:
            recording_table(explorer,choices,name+'_waypoint_table',title='Chosen waypoints',extra=[{'Waypoint':i+1} for i in range(len(choices))])
        steps=st.slider('Steps per pair, including endpoints',3,9,5,key=name+'_bridge_steps')
        if st.button('Build retrieved-song bridge',key=name+'_build_bridge'):
            try:
                rows,curve=experiments.bridge(matrix,[ids.index(i) for i in choices],steps)
                st.session_state[name+'_bridge']=(tuple(choices),steps,[ids[i] for i in rows],curve)
            except ValueError as exc: st.error(str(exc))
    stored=st.session_state.get(name+'_bridge')
    if stored and stored[:2]==(tuple(choices),steps):
        with st.expander('Retrieved bridge and random comparison', expanded=True):
            _,_,selected,curve=stored
            extra=[{column:values[i] for column,values in curve.items()} for i in range(len(selected))]
            recording_table(explorer,selected,name+'_bridge_table',extra=extra,title='Vector-guided bridge')
            math_details('navigation',curve)
            st.subheader('Compare the vector path with a random path',help='Both previews use the exact same first and last songs, the same number of songs, up-to-four-second excerpts and 0.5-second linear crossfades. Random intermediate songs are sampled uniformly without replacement from the catalog, excluding the endpoints. The seed makes a baseline repeatable. For more than two waypoints the random baseline deliberately retains only the first and last, not the middle waypoints. This is a listening comparison, not a statistical test.')
            def refresh_random_songs():
                """A new seed refreshes the comparison songs, scores and crossfade together."""
                st.session_state[name+'_random_seed'] += 1
                st.session_state._playback_epoch = uuid.uuid4().hex

            seed_control, refresh_control = st.columns([2, 1], vertical_alignment='bottom')
            seed=int(seed_control.number_input('Random comparison seed',min_value=0,value=42,step=1,key=name+'_random_seed'))
            refresh_control.button('Refresh random songs', key=name+'_refresh_random', on_click=refresh_random_songs,
                                   help='Resample intermediate songs while keeping the first and last songs and the vector-guided route.')
            random_rows=experiments.random_bridge(len(ids),ids.index(selected[0]),ids.index(selected[-1]),len(selected),seed)
            random_ids=[ids[i] for i in random_rows]
            targets=experiments.path_targets(matrix,[ids.index(i) for i in choices],steps)
            random_curve=experiments.route_scores(matrix,random_rows,targets,ids.index(selected[0]),ids.index(selected[-1]))
            st.subheader('How closely does each route follow the intermediate targets?',help='At step j both routes are compared with the same intended interpolated unit vector z(j). The guided curve is the chosen guided song’s dot product with z(j); the random curve uses the random song at that same position. The random route does not define a new target path. Both endpoints match by construction; interior random scores change with the seed. A high score means vector alignment, not a measured listening preference.')
            comparison=pd.DataFrame({'Step':curve['Step'],'Vector-guided':curve['Fit to interpolated target'],'Random':random_curve['Fit to interpolated target']}).melt('Step',var_name='Route',value_name='Cosine')
            plot(comparison,'Step:O','Cosine:Q','Step along the intended bridge','Cosine to the same intermediate target (−1 to 1)',color='Route:N')
            with st.expander('Songs in the random comparison'):
                recording_table(explorer,random_ids,name+'_random_table',title='Seeded random bridge',extra=[{column:values[i] for column,values in random_curve.items()} for i in range(len(random_ids))])
            # Cache each audio pair by its exact routes; no extra action or loading animation.
            if not AUDIO_ENABLED:
                return
            prepared=[audio_preview(tuple(explorer.lookup[i] for i in path)) for path in (selected,random_ids)]
            for column,(audio,segments),title,suffix in zip(st.columns(2),prepared,['Vector-guided path','Random intermediate songs'],['vector','random']):
                with column:
                    render_timeline(audio,segments,title,key=name+'_timeline_'+suffix)
                    st.download_button('Download '+title.lower(),audio,suffix+'_bridge.wav','audio/wav',key=name+'_download_'+suffix)
            st.caption('The playhead follows the audio clock. During a fade, both song cards show their linear mix gains. Click a timeline segment to seek.')


def steering(explorer,name,result):
    matrix,config=explorer.feature_store(name)
    ids=config.get('track_ids',explorer.ids)
    if name=='CLAP' and result.get('semantic'):
        st.subheader('Steer a song using a text contrast',help='Construct q = L2_normalise(audio + strength × L2_normalise(text_target−text_source)). The direction subtracts one description and adds another in CLAP’s shared space. Strength zero recovers ordinary audio retrieval. Retrieve real songs, excluding the query. This is a semantic-arithmetic hypothesis to inspect by listening, not a reliable instrument editor.')
        song=pick_song(explorer,'Song to steer','steering_song',ids=ids,index=0)
        recording_table(explorer,[song],'steering_source_table',title='Source song')
        math_details('steering')
        contrast=st.selectbox('Text direction',list(semantic.CONTRASTS),key='steering_direction')
        reverse=st.radio('Steering direction',['Forward','Reverse'],horizontal=True,key='steering_orientation')=='Reverse'
        source_prompt,target_prompt=semantic.direction_prompts(contrast,reverse)
        st.caption(f"From: {source_prompt}  →  Toward: {target_prompt}")
        strength=st.slider('Direction strength',0.,2.,.5,.1,key='steering_strength')
        if st.button('Retrieve steered neighbours'):
            try:
                bank=bank_for(result,matrix)
                a,b=source_prompt,target_prompt
                vector=experiments.steer(matrix[ids.index(song)],bank[a],bank[b],strength)
                scores=matrix@vector
                scores[ids.index(song)]=-np.inf
                order=np.argsort(-scores)[:8]
                st.session_state['steered_results']=(song,contrast,reverse,strength,[(ids[i],float(scores[i])) for i in order])
            except ValueError as exc: st.error(str(exc))
        saved=st.session_state.get('steered_results')
        if saved and saved[:4]==(song,contrast,reverse,strength):
            recording_table(explorer,[i for i,_ in saved[4]],'steering_results_table',title='Steered recordings',extra=[{'Cosine to steered vector':score} for _,score in saved[4]])


def listening(explorer,name,result):
    labels=['Navigate between songs']
    if name=='CLAP' and result.get('semantic'): labels.append('Steer a song')
    tabs=st.tabs(labels,key=name+'_listening_mode',on_change='rerun')
    if tabs[0].open:
        with tabs[0]: navigation(explorer,name,result)
    if len(tabs)>1 and tabs[1].open:
        with tabs[1]: steering(explorer,name,result)


def semantic_ui(explorer, result):
    data=result.get('semantic')
    if not data:
        st.info('Prepare the extended language experiments with scripts/analyse_experiments.py.')
        return
    st.subheader('Does changing one concept change the retrieved music?',help='Each pair changes an intended acoustic attribute while retaining a similar sentence structure. Text cosine measures how distinct the two prompt vectors are. Top-20 overlap is |A∩B|/20, where A and B are their full-library retrieval sets. Low overlap means the rankings changed, not that the requested attribute was correctly understood. Independent attribute labels would be needed to measure that.')
    st.dataframe([{'Contrast':r['contrast'],'Text–text cosine':r['text_cosine'],'Top-20 retrieved-set overlap':r['top20_overlap']} for r in data['contrasts']],hide_index=True)
    choice=st.selectbox('Inspect a controlled contrast',[r['contrast'] for r in data['contrasts']])
    row=next(r for r in data['contrasts'] if r['contrast']==choice)
    a,b=st.columns(2)
    for column,key,prompt in ((a,'source_examples',row['source_prompt']),(b,'target_examples',row['target_prompt'])):
        with column:
            st.caption(prompt)
            st.dataframe(row[key],hide_index=True)
            if AUDIO_ENABLED:
                selected=pick_song(explorer,'Listen to a match','contrast_'+key,ids=[r['track_id'] for r in row[key]],index=0)
                st.audio(explorer.lookup[selected].audio_path)
    if choice.startswith('Negation'):
        st.info('“Without drums” is a deliberate stress test. High overlap can reveal weak sensitivity to negation, but listening or labelled drum annotations are needed to determine correctness.')
    st.subheader('Does a combined prompt behave like its ingredients?',help='Rank the library separately for descriptions A, B and their natural-language combination. Report the combined prompt’s top-20 overlap with each ingredient’s top-20. This tests changes in retrieval behaviour under composition; an intersection of retrieval sets is not ground truth for the conjunction.')
    st.dataframe([{k:v for k,v in r.items() if k!='examples'} for r in data['compositions']],hide_index=True)
    for row in data['compositions']:
        with st.expander(row['joint_prompt']): st.dataframe(row['examples'],hide_index=True)

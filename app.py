import streamlit as st
import open_clip
import torch
from PIL import Image
from io import BytesIO

# =====================================
# ページ設定
# =====================================

st.set_page_config(
    page_title="ちいさな森の虫図鑑",
    page_icon="🦋",
    layout="centered"
)

# =====================================
# デザイン設定
# =====================================

st.markdown("""
<style>
.stApp {
    background-color: #F8F1DF;
    color: #594B38;
}

h1, h2, h3 {
    color: #40583F;
    font-family: serif;
}

p {
    color: #594B38;
}

div.stButton > button {
    background-color: #617B55;
    color: white;
    border-radius: 15px;
    border: none;
    padding: 12px;
    width: 100%;
    font-size: 17px;
}

div.stButton > button:hover {
    background-color: #40583F;
    color: white;
}

.card {
    background-color: #FFF9EC;
    padding: 25px;
    border-radius: 18px;
    border: 2px solid #DCE5C9;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)


# =====================================
# 昆虫データ
# =====================================

insects = [
    ("カブトムシ", "Japanese rhinoceros beetle"),
    ("コクワガタ", "Japanese stag beetle"),
    ("ノコギリクワガタ", "Japanese sawtooth stag beetle"),
    ("ミヤマクワガタ", "Miyama stag beetle"),
    ("オオクワガタ", "Japanese giant stag beetle"),
    ("カマキリ", "Japanese praying mantis"),
    ("オオカマキリ", "Japanese giant mantis"),
    ("ショウリョウバッタ", "Japanese grasshopper"),
    ("トノサマバッタ", "Oriental migratory locust"),
    ("キリギリス", "Japanese katydid"),
    ("アブラゼミ", "large brown cicada"),
    ("ミンミンゼミ", "Hyalessa maculaticollis cicada"),
    ("アゲハチョウ", "Asian swallowtail butterfly"),
    ("モンシロチョウ", "small cabbage white butterfly"),
    ("オオムラサキ", "Japanese emperor butterfly"),
    ("カブトムシの幼虫", "rhinoceros beetle larva"),
    ("テントウムシ", "ladybird beetle"),
    ("ナナホシテントウ", "seven spotted ladybird"),
    ("オニヤンマ", "golden ringed dragonfly"),
    ("シオカラトンボ", "common skimmer dragonfly"),
    ("ミツバチ", "honey bee"),
    ("クマバチ", "Japanese carpenter bee"),
    ("アリ", "ant"),
    ("ホタル", "firefly"),
    ("カナブン", "Japanese green chafer"),
    ("タマムシ", "jewel beetle"),
    ("ハンミョウ", "tiger beetle"),
    ("ゲンゴロウ", "predaceous diving beetle"),
    ("ハサミムシ", "earwig"),
    ("カメムシ", "stink bug")
]


# =====================================
# AIモデル読み込み
# =====================================

@st.cache_resource
def load_bioclip():

    model_name = "hf-hub:imageomics/bioclip"

    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name
    )

    tokenizer = open_clip.get_tokenizer(model_name)

    model.eval()

    return model, preprocess, tokenizer


# =====================================
# AIによる昆虫認識
# =====================================

def recognize_insect(image):

    model, preprocess, tokenizer = load_bioclip()

    image_tensor = preprocess(image).unsqueeze(0)

    prompts = [
        f"a photograph of a {english_name}"
        for japanese_name, english_name in insects
    ]

    text_tokens = tokenizer(prompts)

    with torch.inference_mode():

        image_features = model.encode_image(image_tensor)
        text_features = model.encode_text(text_tokens)

        image_features /= image_features.norm(
            dim=-1, keepdim=True
        )

        text_features /= text_features.norm(
            dim=-1, keepdim=True
        )

        similarities = (
            image_features @ text_features.T
        )[0]

    results = similarities.topk(5)

    answer = []

    for score, index in zip(
        results.values,
        results.indices
    ):

        japanese_name, english_name = insects[index.item()]

        answer.append({
            "name": japanese_name,
            "english": english_name,
            "score": float(score.item())
        })

    return answer


# =====================================
# ページ管理
# =====================================

if "page" not in st.session_state:
    st.session_state.page = "home"

if "discoveries" not in st.session_state:
    st.session_state.discoveries = []

if "last_result" not in st.session_state:
    st.session_state.last_result = None

if "last_image" not in st.session_state:
    st.session_state.last_image = None


# =====================================
# ホーム画面
# =====================================

if st.session_state.page == "home":

    st.markdown(
        "<h2 style='text-align:center;'>🌿 萌木の村 🌿</h2>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<h1 style='text-align:center;'>ちいさな森の<br>虫図鑑</h1>",
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="card">
        <h3>森の小さな住人を探しに行こう</h3>
        <p>
        足元の草むらや木の枝、花のそば。<br>
        そこには、まだ知らない虫たちの世界が広がっています。
        </p>
        <p>
        見つけた虫を調べて、<br>
        自分だけの図鑑を作りましょう。
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.write("")

    col1, col2 = st.columns(2)

    with col1:

        if st.button("📷 虫を調べる"):
            st.session_state.page = "camera"
            st.rerun()

    with col2:

        if st.button("📖 わたしの虫図鑑"):
            st.session_state.page = "collection"
            st.rerun()


# =====================================
# カメラ・認識画面
# =====================================

elif st.session_state.page == "camera":

    if st.button("🏡 ホームに戻る"):
        st.session_state.page = "home"
        st.rerun()

    st.title("📷 森の虫を調べよう")

    st.write(
        "虫の写真を撮影するか、保存済みの写真を選んでください。"
    )

    camera_photo = st.camera_input("カメラで撮影する")

    uploaded_photo = st.file_uploader(
        "または写真を選択する",
        type=["jpg", "jpeg", "png"]
    )

    photo = (
        camera_photo
        if camera_photo is not None
        else uploaded_photo
    )

    if photo is not None:

        image = Image.open(photo).convert("RGB")

        st.image(
            image,
            caption="森で見つけた虫",
            use_container_width=True
        )

        if st.button("🔍 BioCLIPで調べる"):

            try:

                with st.spinner(
                    "森の図鑑を調べています..."
                ):

                    results = recognize_insect(image)

                    st.session_state.last_result = results
                    st.session_state.last_image = image.copy()

                st.success("調査が終わりました！")

            except Exception as e:

                st.error(f"認識中にエラーが発生しました: {e}")

    # 認識結果

    if st.session_state.last_result is not None:

        st.markdown("---")

        st.subheader("🌱 AIの調査結果")

        st.write("この写真に近い昆虫の候補です。")

        for i, result in enumerate(
            st.session_state.last_result
        ):

            st.markdown(
                f"**第{i+1}候補：{result['name']}**"
            )

            st.progress(
                max(0.0, min(1.0, (result["score"] + 1) / 2))
            )

            st.caption(
                f"画像との類似度スコア：{result['score']:.4f}"
            )

        st.info(
            "類似度スコアはAIが画像と候補名を比較した値です。"
            "正解率や確率を表すものではありません。"
        )

        st.caption(
            "※現在は登録した30種類の昆虫から候補を選んでいます。"
            "リストにない昆虫は正しく識別できない場合があります。"
        )

        if st.button("📖 図鑑に登録する"):

            image_bytes = BytesIO()

            st.session_state.last_image.save(
                image_bytes,
                format="JPEG"
            )

            st.session_state.discoveries.append({
                "image": image_bytes.getvalue(),
                "results": st.session_state.last_result
            })

            st.session_state.last_result = None
            st.session_state.last_image = None

            st.success("図鑑に登録しました！")


# =====================================
# 自分の虫図鑑
# =====================================

elif st.session_state.page == "collection":

    if st.button("🏡 ホームに戻る"):
        st.session_state.page = "home"
        st.rerun()

    st.title("📖 わたしの虫図鑑")

    st.write(
        "これまでに出会った森の住人たちです。"
    )

    if len(st.session_state.discoveries) == 0:

        st.info(
            "まだ虫が登録されていません。"
            "森に出かけてみましょう！"
        )

    else:

        for i, discovery in enumerate(
            st.session_state.discoveries
        ):

            st.markdown("---")

            st.subheader(f"🌿 発見した虫 {i+1}")

            image = Image.open(
                BytesIO(discovery["image"])
            )

            st.image(
                image,
                use_container_width=True
            )

            best_result = discovery["results"][0]

            st.markdown(
                f"### 🦋 {best_result['name']}"
            )

            st.write("AIによる認識候補：")

            for result in discovery["results"][:3]:

                st.write(
                    f"- {result['name']} "
                    f"（類似度 {result['score']:.4f}）"
                )

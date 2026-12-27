"""Fixed texts of the report: paragraphs, captions, tables of the methods and links."""

INTRO = (
    "A vision model does not see your tabular data: it sees these synthetic images. What does not "
    "reach them cannot be recovered by any later layer. This report looks at "
    "them before you spend time training, says what it found, explains why it happens and "
    "gives the code to change it."
)
INTRO_LIMITS = (
    "It describes the synthetic images. It does not predict which ones will give better results: that is for "
    "your validation data to say."
)
# Always the first paragraph: TINTOLIB is then always reference 1.
GENERATED = ("Generated with TINTOlib, a Python library that transforms tabular data into synthetic images for deep neural networks.", ("TINTOLIB",))
# Always in "Learn more", in this order.
CITE = ("If TINTOlib is useful in your work, please cite its article.", ("TINTOLIB",))
LINKS = (
    ("Examples and tutorials", "https://www.manuelcastillo.eu/blog/"),
    ("Documentation", "https://tintolib.readthedocs.io/en/latest/"),
    ("Source code", "https://github.com/oeg-upm/TINTOlib"),
    ("Python package", "https://pypi.org/project/TINTOlib/"),
)
SHORT_NONE = "No problem was found in what was checked."
SHORT_ONE = "There is one thing to look at before you train: {titles}."
SHORT_MANY = "There are {n} things to look at before you train, in this order: {titles}."

# detail="basic": the essentials.
BASIC_SPATIAL = "Neighboring pixels tend to be alike when Moran's I is above the column \"If random\" and Geary's C is below 1. Compare two methods or two image sizes on J, and only with a similar number of pixels and neighbors. These are not significance tests, and a higher Moran's I does not mean that a model learns better."
BASIC_SIZES = "They come only from counting pixels. Compare them with validation data."
BASIC_MORE = 'The full report explains how each thing happens, why it matters, how to check it and what has been published: `report.save("report.html")`.'

# Figures: title, what it shows, why it matters.
FIGURES = {
    "pixels": ("What each pixel holds", "Each colored area is a pixel, or a group of pixels, with something in it.", "It is the key to read everything else: without it, a bright pixel is only a bright pixel."),
    # "pixels" with blur active: the figure shows the centers, not what changes each pixel.
    "pixels_blur": ("Where each feature has its center", "Each colored pixel is the center of a feature, or of several. Blur also changes the pixels around it.", "It is the key to read everything else: without it, a bright pixel is only a bright pixel."),
    "clusters": ("What each pixel holds, and how many samples it represents", "Each pixel is a cluster. The number is how many TRAIN samples the fitted model assigns to it; it does not come from the gray levels.", "A cluster with many samples describes a common pattern. One with very few describes little more than those cases."),
    "average": ("The average synthetic image, and where the rows differ", "On the left, the average of the synthetic images of TRAIN. On the right, the standard deviation of each pixel between rows.", "A model learns from what changes. A pixel that is always the same gives no way to tell one row from another."),
    "similarity": ("Do similar features sit together?", "Compare pairs of features: across, their distance in the synthetic image; up, how different they are in the data. If the line goes up, similar features tend to be close. The line is the median and the band, the middle half of the pairs.", "A CNN combines what is close. If features that are alike are neighbors, its first filters can use them together."),
    "similarity_goal": {
        True: "{method} tries to place similar features close together. This figure describes the result; it is not the quantity that the method optimizes.",
        False: "{method} does not look for this: its positions come from a Fourier transform.",
    },
    "semivariogram": ("Are nearby pixels alike?", "The line is how different two pixels are, by the distance between them, counted in steps along rows and columns. It uses the pixels that some feature can change (J). The dashed line is what you would get, on average, with the same values placed at random. Points below it are more alike than at random; points with few pairs are not reliable.", "It shows whether nearby pixels are more alike than distant ones. It describes the layout; it does not say whether a model will use it."),
    "overview": ("What changes each pixel", "On the left, what each pixel is. On the right, how many features change it.", "A pixel where no feature showed a change can be background, hold something constant or be undetermined: the colors on the left say which. A pixel changed by many features mixes them."),
    "images": ("Some of your synthetic images", "All of them share one scale.", "Look for differences between rows that you know are different. Small differences can be hard to see in the colors: the exact values are in the arrays."),
}

# Added to the caption of the figure "overview" when a map of the channel drawn has one color.
OVERVIEW_ONE_COLOR = "{where} both maps have a single color. In this check, every pixel is changed by {count} and varies between these rows, so none is empty or constant."
OVERVIEW_ONE_COLOR_CLUSTERS = "This is normal in CLUSTERS, because each pixel depends on all the features at once."
OVERVIEW_ONE_CLASS = "{where} the map on the left has a single color. In this check, every pixel is changed by some feature and varies between these rows, so none is empty or constant."

# CLUSTERS with aggloKNN: its counts are the votes of the k-NN, not the sizes of the clusters.
CLUSTERS_WHY_KNN = "With aggloKNN, each row goes to the cluster with the most neighbors around it, so a small cluster can get none."
TILE_SAMPLES_KNN = "the k-NN assigns between {min} and {max} samples to each"
FEWEST = "The clusters with fewest of the {N} TRAIN samples are"
FEWEST_KNN = "The clusters to which the k-NN assigns fewest of the {N} TRAIN samples are"

# mixMethod: the channels of aggloKNN, left out of the range of the counts (one, or several).
TILE_APART = (", channel {channel} apart", ", channels {channel} apart")
FEWEST_APART = (
    "The clusters with fewest of the {N} TRAIN samples, channel {channel} apart, are",
    "The clusters with fewest of the {N} TRAIN samples, channels {channel} apart, are",
)

SPATIAL_TITLE = "Spatial statistics: G, J and S"
SPATIAL_INTRO = "The same statistic can say different things depending on the pixels it uses, so each one is given on its own set of pixels, its domain."
SPATIAL_DOMAINS = {
    "G": "the whole synthetic image",
    "J": "the pixels that some feature can change",
    "S": "the pixels of J that vary in these rows",
    "J = S": "the pixels that some feature can change; all of them vary in these rows",
}
# After what J is, by its quality: what else it could hold.
SPATIAL_J_QUALITY = {
    "lower_bound": " (at least these)", "value_dependent": " (with the values tried)",
    "estimated": " (approximate)",
}
# Under the table: how many rows are behind the averages, and the images without a value.
SPATIAL_ROWS = "These are averages over the synthetic images of {n} TRAIN rows, measured before zoom and before the PNG."
SPATIAL_SAMPLE = "These are averages over the synthetic images of {n} of the {N} TRAIN rows, measured before zoom and before the PNG."
SPATIAL_LEFT_OUT = (
    "{k} of them has no value in {domains} and is left out.",
    "{k} of them have no value in {domains} and are left out.",
)
SPATIAL_HEAD = ("Domain", "What it is", "Pixels", "Share", "Neighbor pairs", "Moran's I", "If random", "Geary's C")
SPATIAL_READ = "Neighboring pixels tend to be alike when Moran's I is above the column \"If random\", and to be different when it is below. That column is what the same values placed at random would give on average, -1/(pixels - 1): close to 0 with many pixels, but not with few. Geary's C goes the other way: below 1 when they are alike, 1 on average at random and above 1 when they are different. Two pixels are neighbors when they share a side."
SPATIAL_WHY = "On G the empty pixels count too, so the value can describe the background more than your features. Compare two methods or two image sizes on J, and only if they have a similar number of pixels and neighbors."
SPATIAL_NO_EDGES = "A dash means that it cannot be computed: no two pixels of that domain touch, or they do not vary."
SPATIAL_NOT_COMPUTED = "Some values were not computed: see Not checked."
SPATIAL_BLUR = "With blur, neighboring pixels tend to be alike because of the blur itself, so a high value describes the blur more than the data."
SPATIAL_LIMITS = "These are descriptions, not significance tests, and a higher Moran's I does not mean that a model learns better."
# Whether the other rows change a synthetic image: what was seen on k rows, in a batch of m.
BATCH_SENTENCES = {
    "identical": "In the {k} rows that were tried, the synthetic image is the same drawn alone or in a batch of {m} rows.",
    "rounding_differences": "In the {k} rows that were tried, the synthetic image drawn alone or in a batch of {m} rows is almost the same: no pixel changes by more than about a millionth of its value.",
    "different": "In the {k} rows that were tried, the synthetic image changes when it is drawn in a batch of {m} rows.",
}
BATCH_ANSWERS = {"identical": "not seen", "rounding_differences": "tiny", "different": "yes"}
BATCH_TILE = "effect of the other rows ({k} rows tried)"

# DistanceMatrix and Combination scale the values of each row before writing anything.
ROW_TILE = "by row"
ROW_TILE_LABEL = {
    "DistanceMatrix": "scale of the values, before the PNG",
    "Combination": "scale of the values, before the PNG, in channels R and B",
}
ROW_EXPORT = {
    "DistanceMatrix": " Before that, the method scales the values of each row on their own.",
    "Combination": " Before that, the method scales the values of each row on their own, in channels R and B.",
}

SIZES_TITLE = "Image sizes to compare"
SIZES_HEAD = ("Option", "Size (height x width)", "Pixels", "Pixels to spare")
SIZES_SPARE_BLUR = "Pixels without a center"  # with blur, instead of the last column
SIZES_NAMES = {
    "current": "The one you have", "square": "Smallest square", "compact": "Most compact rectangle",
    "room": "Square with some room",
}
SIZES_TOO_SMALL = "too small"  # instead of the number, when there are more features or clusters than pixels
SIZES_READ = "They come only from counting pixels, for {n} {items}. The note {id} explains when each one makes sense."
SIZES_READ_SMALL = "With one pixel for each of the {n} {items}, the synthetic image needs at least {n} pixels. The note BP1 explains what happens now and how to change it."
SIZES_ONLY = "The image size is {height}x{width}: it is already the smallest one that holds the {n} {items}."
SIZES_FIXED = "In {method} you do not choose the size of the synthetic image: {reason}."
SIZES_FIXED_REASONS = {
    "BIE": "it has one row for each feature and one column for each bit",
    "BarGraph": "it is a square that depends on the number of features, the width of the bars and the gap",
    "DistanceMatrix": "it has one row and one column for each feature",
    "Combination": "it has one row and one column for each feature",
}
SIZES_OTHER = {
    "SuperTML": "In SuperTML the synthetic image is 224x224 by default, and `image_size=(height, width)` also accepts a rectangle. The font does not change with it, so check that the text still fits.",
    "FeatureWrap": "In FeatureWrap the synthetic image is 8x8 by default, and `image_size=(height, width)` also accepts a rectangle, as long as all the bits fit: each pixel holds eight.",
}
DOMAIN_LABELS = {  # legend of "What each pixel is"
    "S": "S: changed by a feature, varies in the rows", "J": "J only: changed by a feature, constant in the rows",
    "B": "B: background", "undetermined": "undetermined",
}
NOT_A_SCORE = "These figures describe the layout. They are not a score: smoother synthetic images, or similar features closer together, do not guarantee better predictions."
NOT_A_SCORE_PUB = ("In a preprint on gene expression, giving each gene its own pixel made the synthetic images less smooth and the predictions better.", ("LIAN",))
SEMIVARIOGRAM_PUB = ("The authors of TabMap use the same kind of figure to compare their layout with a random one.", ("TABMAP",))
BLUR_SEMIVARIOGRAM = "With blur, nearby pixels tend to be alike because of the blur itself: this figure then describes the blur more than the data."

# About each method: (heading, text, references).
PLACES, MEANS, AUTHORS, LIBRARY = "How it places the features", "What a pixel means", "What its authors say", "In TINTOlib"
METHODS = {
    "TINTO": (
        (PLACES, "It reduces the features to two dimensions, with PCA or t-SNE, and rounds each position to a pixel.", ("TINTO",)),
        (MEANS, "One feature. With blur, the pixels around it also carry part of its value.", ("TINTO",)),
        (AUTHORS, "The settings of the reduction and of the blur play a major role, and the seed of t-SNE can make features overlap.", ("TINTO",)),
        (LIBRARY, "PCA and no blur by default. Features are relocated when the settings allow it, so that no two share a pixel.", ()),
    ),
    "IGTD": (
        (PLACES, "It ranks the pairs of features by how similar they are and the pairs of pixels by how close they are, and exchanges features until the two rankings agree as well as possible.", ("IGTD",)),
        (MEANS, "One feature. If there are more pixels than features, the rest are empty.", ("IGTD",)),
        (AUTHORS, "It should work best when the relations between features can be described by their similarity. If the features are independent, there is no neighborhood to use.", ("IGTD",)),
        (LIBRARY, "Similarity is measured with the Pearson correlation by default. The scale of the synthetic images is learned in `fit`, so none of them depends on the rows drawn with it.", ()),
    ),
    "REFINED": (
        (PLACES, "It projects the features to two dimensions with multidimensional scaling, and then exchanges neighbors to respect the original distances better.", ("REFINED",)),
        (MEANS, "One feature: no two of them share a pixel.", ("REFINED_ENS",)),
        (AUTHORS, "Different distances give different maps of the same data, and combining several of them improved their results.", ("REFINED_ENS",)),
        (LIBRARY, "It uses the metric scaling of scikit-learn; the article uses a Bayesian one. The PNG uses the `viridis` color map by default.", ()),
    ),
    "DeepInsight": (
        (PLACES, "It reduces the features to two dimensions so that similar ones are close, and turns each position into a pixel.", ("DEEPINSIGHT",)),
        (MEANS, "One feature, or the average of those that share it, weighted by relevance with the option `group_method='rev'`.", ("DEEPINSIGHT",)),
        (AUTHORS, "Choose the image size from the number of features and the memory available: if it is too small, many features overlap.", ("DEEPINSIGHT",)),
        (LIBRARY, "PCA by default; the article uses t-SNE or kernel PCA. Features are relocated when the settings allow it, so that no two share a pixel.", ()),
    ),
    "Fotomics": (
        (PLACES, "It applies a Fourier transform to each row and uses the average real and imaginary parts as the position of each feature.", ("FOTOMICS",)),
        (MEANS, "One feature, or the average of those that share it, weighted by relevance with the option `group_method='rev'`.", ("FOTOMICS",)),
        (AUTHORS, "Use a synthetic image large enough for your features, within what your hardware allows, and keep the same order of features for every sample.", ("FOTOMICS",)),
        (LIBRARY, "It adds other ways to assign the pixels and to treat outliers. Features are relocated when the settings allow it, so that no two share a pixel.", ()),
    ),
    "Clusters": (
        (PLACES, "It does not place features. It learns groups, densities or factors from the TRAIN rows, without the target, and each pixel is one of them.", ("CLUSTERS",)),
        (MEANS, "How the row relates to one group or factor. With `kde`, how common the value of one feature is.", ("CLUSTERS",)),
        (AUTHORS, "It is an alternative view of the data, not a better one in general. The best variant changes when the synthetic image is used alone and when it is used with the tabular data.", ("CLUSTERS",)),
        (LIBRARY, "`kmeans` with 16 clusters by default.", ()),
    ),
    "BarGraph": ((PLACES, "In the order of the columns: each feature is a bar.", ("BARS",)), (MEANS, "Part of the bar of one feature, which is longer when the value is larger.", ("BARS",))),
    "DistanceMatrix": ((PLACES, "In the order of the columns, along both sides of the synthetic image.", ("BARS",)), (MEANS, "The difference between two features of the same row.", ("BARS",)), (LIBRARY, "The differences of each row are scaled from 0 to 1 with the smallest and the largest of that same row, before anything is written. So the same gray can mean a different difference in two rows, also with `format=\"npy\"`.", ())),
    "Combination": ((PLACES, "In the order of the columns, in three channels.", ("BARS",)), (MEANS, "In R, the difference between two features; in G, a bar; in B, the value of each feature repeated along its row.", ("BARS",)), (LIBRARY, "In channels R and B, the values of each row are scaled from 0 to 1 with the smallest and the largest of that same row, before anything is written. So the same level can mean a different value in two rows, also with `format=\"npy\"`.", ())),
    "SuperTML": ((PLACES, "In the order of the columns or, with `feature_importance=True`, by importance.", ("SUPERTML",)), (MEANS, "Part of the digits of a value, which is written as text.", ("SUPERTML",))),
    "FeatureWrap": ((PLACES, "In the order of the columns, as a sequence of bits that fills the synthetic image row by row.", ("FEATUREWRAP",)), (MEANS, "Eight bits, which can belong to more than one feature. Each feature is cut into intervals, learned in `fit`, and its bits say in which one the value falls.", ("FEATUREWRAP",))),
    "BIE": ((PLACES, "In the order of the columns or, in the correlated variant, starting with the feature most correlated with the target and following with the most correlated with the previous one.", ("BIE",)), (MEANS, "One bit of the number, which is stored with 32 or 64 bits.", ("BIE",))),
}

# The summary that fit and fit_transform print (_summary.py).
SUMMARY_TITLE = "MORPHOLOGY REPORT: what your synthetic images hold"
SUMMARY_FEATURES = "YOUR FEATURES"
SUMMARY_PIXELS = "YOUR PIXELS"
SUMMARY_PROBLEMS = "LOOK AT THIS BEFORE YOU TRAIN"
SUMMARY_OTHERS = "ALSO WORTH KNOWING"
SUMMARY_UNCHECKED = "NOT CHECKED"

SUMMARY_ALL = "All {F} features change the synthetic image"
SUMMARY_SOME = "{r} of {F} features change the synthetic image"
SUMMARY_NO_SHARED = ", and no two of them share a pixel"
SUMMARY_NO_CENTER = ", and no two of them have the same center"  # with blur
SUMMARY_SEE_BELOW = "{r} of {F} features change the synthetic image: see why below."
SUMMARY_ALL_SEE_BELOW = "All {F} features change the synthetic image, but some of them share a pixel: see below."
SUMMARY_NONE_LOST = "In this check, no feature was lost."
SUMMARY_UNPROBED_TIME = "The features were not checked one by one: it takes longer than this summary allows."
SUMMARY_UNPROBED = "The features were not checked one by one."
SUMMARY_PIXEL = "What a pixel means: {meaning}"
SUMMARY_CLUSTER_PIXELS = "CLUSTERS groups rows, not features: each pixel is one cluster of training rows, and its value says how a row relates to that cluster."
SUMMARY_FACTOR_PIXELS = "Each pixel is one latent factor, not a feature: it combines all the features and is learned from the training rows."
SUMMARY_FACTOR_CHANNEL = (  # mixMethod: one factor channel, several
    "In channel {channel}, each pixel is one latent factor.",
    "In channels {channel}, each pixel is one latent factor.",
)
SUMMARY_CELLS = "Each synthetic image has {cells} pixels for {n} {things}."
SUMMARY_EMPTY = "The other {k} are empty."
SUMMARY_EMPTY_ONE = "The other one is empty."

SUMMARY_CHANGED_EXACT = "The features change {j} of the {cells} pixels ({p}){channels}."
SUMMARY_UNCHANGED_EXACT = "The other {k} do not hold any feature."
SUMMARY_UNCHANGED_ONE = "The other one does not hold any feature."
SUMMARY_CHANGED_SEEN = "In this check, the features change {j} of the {cells} pixels ({p}){channels}."
# with a feature that does not change the synthetic image, but can hold a pixel of it
SUMMARY_UNCHANGED_HELD = "The other {k} did not change."
SUMMARY_UNCHANGED_HELD_ONE = "The other one did not change."
SUMMARY_UNCHANGED_CONSTANT = "Some of them can hold a feature that is constant in these rows."
SUMMARY_UNCHANGED_CONSTANT_ONE = "It can hold a feature that is constant in these rows."
SUMMARY_UNCHANGED_SEEN = "No change was seen in the other {k}."
SUMMARY_UNCHANGED_SEEN_ONE = "No change was seen in the other one."
ANY_CHANNEL = ", in at least one channel"  # also in the tile of the report
AT_LEAST = " (at least)"  # the tile, when J is a lower bound
SUMMARY_INVALID = "{k} of the {n} rows drawn gave values that are not finite and are left out."
SUMMARY_NO_SPATIAL = "It could not be computed whether neighboring pixels are alike."
SUMMARY_APART = "These {j} pixels do not touch each other, so it cannot be measured whether neighboring pixels are alike."
SUMMARY_ALONE = "This pixel does not touch any other, so it cannot be measured whether neighboring pixels are alike."
SUMMARY_SPATIAL = "{where}, Moran's I is {m} and Geary's C is {g}. With the same values placed at random, Moran's I would be {r} on average."
SUMMARY_WHERE = "On these pixels"
SUMMARY_WHERE_HELD = "On the pixels with a {thing}"  # CLUSTERS, with empty pixels left
SUMMARY_SPATIAL_CHANNELS = "{where}, by channel: {channels}."
SUMMARY_SPATIAL_CHANNEL = "{channel}, Moran's I {m} ({r} at random) and Geary's C {g}"
SUMMARY_SPATIAL_MISSING = (  # one channel, several
    "It could not be computed in channel {channel}.",
    "It could not be computed in channels {channel}.",
)
SUMMARY_SPATIAL_READ_CHANNELS = "Neighboring pixels tend to be alike when Moran's I is above its value at random and Geary's C is below 1."
SUMMARY_SPATIAL_READ = "Neighboring pixels tend to be alike when Moran's I is above that value and Geary's C is below 1."
SUMMARY_SMALLEST = "The smallest square image size for {n} {items} is {a}x{a}."
SUMMARY_TOO_SMALL = "The image size is too small to give each of the {n} {items} its own pixel."

SUMMARY_BP2 = "Each synthetic image is scaled to its own minimum and maximum, so the same {word} can mean different values in two of them."
SUMMARY_BP2_LIMITS = 'create the encoder with png_clip={limits}, or save with format="npy".'
SUMMARY_BP2_NPY = 'save with format="npy".'
SUMMARY_WHAT = "What to do: {what}"
SUMMARY_CODE = "The complete report has the code."

SUMMARY_ROW_SCALE = {  # the first line of "also worth knowing"
    "DistanceMatrix": "Each row has its own scale, also with format=\"npy\": the same gray can mean different values in two synthetic images.",
    "Combination": "In channels R and B, each row has its own scale, also with format=\"npy\": the same gray can mean different values in two synthetic images.",
}
SUMMARY_BP11 = "Flips and rotations move the features: the position of a pixel says which one it is."
SUMMARY_BP11_CLUSTERS = "Flips and rotations move the {things}: the position of a pixel says which one it is."
SUMMARY_BP6 = "The layout can change between fits: keep the fitted encoder with your model."
SUMMARY_BP6_ORDER = "The layout follows the order of your columns: another order gives other synthetic images."
SUMMARY_BP9 = "A pixel is not always one feature: before reading an attribution map, see which ones it holds."
SUMMARY_BP3 = "Blur is active: it spreads each feature over its neighbors. Choose its settings with validation data."
SUMMARY_BP12 = 'The PNG shows one number as a color: with cmap="gray", one channel is enough.'

SUMMARY_TIME = "This summary has a limit of about 30 seconds, so it left out: {left}. The complete report has more time."
SUMMARY_REASON = "{what}: {why}."

SUMMARY_LIMITS = "This describes the synthetic images. It does not predict the performance of a model: compare your options with validation data."
SUMMARY_SEE = "SEE THE COMPLETE REPORT: all the figures, why each thing happens and how to fix it"
SUMMARY_SNIPPET = (  # the first two lines are also the ones of the short text
    "from TINTOlib.morphology import analyze_morphology",
    "report = analyze_morphology(encoder, X_train)   # only the features of your training data",
    'report.save("report.html")                      # or "report.pdf"',
    'report.save("short.html", detail="basic")       # the essentials',
)
SUMMARY_CITE = (
    "Please cite: Liu et al. (2025). TINTOlib. SoftwareX 32, 102444.",
    "             https://doi.org/10.1016/j.softx.2025.102444",
)
SUMMARY_HIDE = "To hide this summary, use report=False."

SUMMARY_UNAVAILABLE = "MORPHOLOGY REPORT: not available for this fit ({why})."
SUMMARY_UNAVAILABLE_TRY = "The encoder is fitted and works as usual. To see the error or try again:"
SUMMARY_UNAVAILABLE_LARGE = "The encoder is fitted and works as usual. To analyze them:"
SUMMARY_TOO_LARGE = "the training data take more than 1 GiB"
SUMMARY_TOO_FEW = "it needs at least two rows"

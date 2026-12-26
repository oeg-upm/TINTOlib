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
BASIC_SPATIAL = "Neighboring pixels are alike when Moran's I is above the column \"If random\" and Geary's C is below 1. Compare two methods or two canvases on J, and only with a similar number of pixels and neighbors. These are not significance tests, and a higher Moran's I does not mean that a model learns better."
BASIC_SIZES = "They come only from counting pixels. Compare them with validation data."
BASIC_MORE = 'The full report explains how each thing happens, why it matters, how to check it and what has been published: `report.save("report.html")`.'

# Figures: title, what it shows, why it matters.
FIGURES = {
    "pixels": ("What each pixel holds", "Each colored area is a pixel, or a group of pixels, with something in it.", "It is the key to read everything else: without it, a bright pixel is only a bright pixel."),
    "clusters": ("What each pixel holds, and how many samples it represents", "Each pixel is a cluster. The number is how many TRAIN samples the fitted model assigns to it; it does not come from the gray levels.", "A cluster with many samples describes a common pattern. One with very few describes little more than those cases."),
    "average": ("The average synthetic image, and where the rows differ", "On the left, the average of the synthetic images of TRAIN. On the right, the standard deviation of each pixel between rows.", "A model learns from what changes. A pixel that is always the same gives no way to tell one row from another."),
    "similarity": ("Do similar features sit together?", "Compare pairs of features: across, their distance in the synthetic image; up, how different they are in the data. If the line goes up, similar features are close.", "A CNN combines what is close. If features that are alike are neighbors, its first filters can use them together."),
    "similarity_goal": {
        True: "{method} tries to place similar features close together. This figure describes the result; it is not the quantity that the method optimizes.",
        False: "{method} does not look for this: its positions come from a Fourier transform.",
    },
    "semivariogram": ("Are nearby pixels alike?", "The line is how different two pixels are, by the distance between them. The dashed line is what you would get, on average, with the same values placed at random. Points below it are more alike than at random; points with few pairs are not reliable.", "It shows whether the synthetic image has a structure that a filter can use, or whether the features could have been placed anywhere."),
    "overview": ("What changes each pixel", "On the left, what each pixel is. On the right, how many features change it.", "A pixel where no feature showed a change can be background, hold something constant or be undetermined: the colors on the left say which. A pixel changed by many features mixes them."),
    "images": ("Some of your synthetic images", "All of them share one scale.", "Look for differences between rows that you know are different. Small differences can be hard to see in the colors: the exact values are in the arrays."),
}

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
    "G": "the whole canvas",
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
SPATIAL_ROWS = "These are averages over the synthetic images of {n} TRAIN rows."
SPATIAL_SAMPLE = "These are averages over the synthetic images of {n} of the {N} TRAIN rows."
SPATIAL_LEFT_OUT = (
    "{k} of them has no value in {domains} and is left out.",
    "{k} of them have no value in {domains} and are left out.",
)
SPATIAL_HEAD = ("Domain", "What it is", "Pixels", "Share", "Neighbors", "Moran's I", "If random", "Geary's C")
SPATIAL_READ = "Neighboring pixels are alike when Moran's I is above the column \"If random\", and different when it is below. That column is what the same values placed at random would give on average, -1/(pixels - 1): close to 0 with many pixels, but not with few. Geary's C goes the other way: below 1 when they are alike, 1 on average at random and above 1 when they are different. Two pixels are neighbors when they share a side."
SPATIAL_WHY = "On G the empty pixels count too, so the value can describe the background more than your features. Compare two methods or two canvases on J, and only if they have a similar number of pixels and neighbors."
SPATIAL_NO_EDGES = "A dash means that it cannot be computed: no two pixels of that domain touch, or they do not vary."
SPATIAL_NOT_COMPUTED = "Some values were not computed: see Not checked."
SPATIAL_BLUR = "With blur, neighboring pixels are alike by construction, so a high value describes the blur more than the data."
SPATIAL_LIMITS = "These are descriptions, not significance tests, and a higher Moran's I does not mean that a model learns better."
# Whether the other rows change a synthetic image: what was seen on k rows, in a batch of m.
BATCH_SENTENCES = {
    "identical": "In the {k} rows that were tried, the synthetic image is the same drawn alone or in a batch of {m} rows.",
    "rounding_differences": "In the {k} rows that were tried, the synthetic image drawn alone or in a batch of {m} rows is almost the same: no pixel changes by more than about a millionth of its value.",
    "different": "In the {k} rows that were tried, the synthetic image changes when it is drawn in a batch of {m} rows.",
}
BATCH_ANSWERS = {"identical": "not seen", "rounding_differences": "tiny", "different": "yes"}
BATCH_TILE = "effect of the other rows ({k} rows tried)"

SIZES_TITLE = "Canvas sizes to compare"
SIZES_HEAD = ("Canvas", "Size (height x width)", "Pixels", "Pixels to spare")
SIZES_NAMES = {
    "current": "The one you have", "square": "Smallest square", "compact": "Most compact rectangle",
    "room": "Square with some room",
}
SIZES_TOO_SMALL = "too small"  # instead of the number, when there are more features or clusters than pixels
SIZES_READ = "They come only from counting pixels, for {n} {items}. The note {id} explains when each one makes sense."
SIZES_READ_SMALL = "With one pixel for each of the {n} {items}, the canvas needs at least {n} pixels. The note BP1 explains what happens now and how to change it."
SIZES_ONLY = "The canvas is {height}x{width}: it is already the smallest one that holds the {n} {items}."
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
BLUR_SEMIVARIOGRAM = "With blur, nearby pixels are alike by construction: this figure then describes the blur more than the data."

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
        (MEANS, "One feature, or the average of those that share it.", ("DEEPINSIGHT",)),
        (AUTHORS, "Choose the canvas from the number of features and the memory available: if it is too small, many features overlap.", ("DEEPINSIGHT",)),
        (LIBRARY, "PCA by default; the article uses t-SNE or kernel PCA. Features are relocated when the settings allow it, so that no two share a pixel.", ()),
    ),
    "Fotomics": (
        (PLACES, "It applies a Fourier transform to each row and uses the average real and imaginary parts as the position of each feature.", ("FOTOMICS",)),
        (MEANS, "One feature, or the average of those that share it.", ("FOTOMICS",)),
        (AUTHORS, "Use a canvas large enough for your features, within what your hardware allows, and keep the same order of features for every sample.", ("FOTOMICS",)),
        (LIBRARY, "It adds other ways to assign the pixels and to treat outliers. Features are relocated when the settings allow it, so that no two share a pixel.", ()),
    ),
    "Clusters": (
        (PLACES, "It does not place features. It learns groups, densities or factors from the TRAIN rows, without the target, and each pixel is one of them.", ("CLUSTERS",)),
        (MEANS, "How the row relates to one group or factor. With `kde`, how common the value of one feature is.", ("CLUSTERS",)),
        (AUTHORS, "It is an alternative view of the data, not a better one in general. The best variant changes when the synthetic image is used alone and when it is used with the tabular data.", ("CLUSTERS",)),
        (LIBRARY, "`kmeans` with 16 clusters by default.", ()),
    ),
    "BarGraph": ((PLACES, "In the order of the columns: each feature is a bar.", ("BARS",)), (MEANS, "Part of the bar of one feature: the value is its length.", ("BARS",))),
    "DistanceMatrix": ((PLACES, "In the order of the columns, along both sides of the synthetic image.", ("BARS",)), (MEANS, "The difference between two features of the same row.", ("BARS",))),
    "Combination": ((PLACES, "In the order of the columns, in three channels.", ("BARS",)), (MEANS, "In R, the difference between two features; in G, a bar; in B, the value of each feature repeated along its row.", ("BARS",))),
    "SuperTML": ((PLACES, "In the order of the columns or, with `feature_importance=True`, by importance.", ("SUPERTML",)), (MEANS, "Part of the digits of a value, which is written as text.", ("SUPERTML",))),
    "FeatureWrap": ((PLACES, "In the order of the columns, as a sequence of bits that fills the synthetic image row by row.", ("FEATUREWRAP",)), (MEANS, "Eight bits, which can belong to more than one feature.", ("FEATUREWRAP",))),
    "BIE": ((PLACES, "In the order of the columns or, in the correlated variant, starting with the feature most correlated with the target and following with the most correlated with the previous one.", ("BIE",)), (MEANS, "One bit of the number, as the computer stores it.", ("BIE",))),
}

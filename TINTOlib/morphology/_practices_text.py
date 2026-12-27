"""Texts and references of ``MorphologyReport.good_practices``, without logic.

Placeholders in braces are filled by the code; backticks mark code.
"""

EVIDENCE_CODE = "TINTOlib code"
EVIDENCE_METHOD = "how the method works"
EVIDENCE_EXPERIMENTS = "development experiments"
EVIDENCE_GENERAL = "general practice"
EVIDENCE_PUBLISHED = "published work"

DISPLAY_NAMES = {"Clusters": "CLUSTERS"}

# Comments of the code that the notes propose.
KEEP = "# keep your other settings"


# references: (short form, full form, article or preprint) ----------------------------------
REFERENCES = {
    "TINTOLIB": ("Liu et al., 2025", "Liu, Gonzalez-Fernandez, Castillo-Cara and Garcia-Castro (2025). TINTOlib: A Python library for transforming tabular data into synthetic images for deep neural networks. SoftwareX 32, 102444. https://doi.org/10.1016/j.softx.2025.102444", "article"),
    "TINTO": ("Castillo-Cara et al., 2023", "Castillo-Cara, Talla-Chumpitaz, Garcia-Castro and Orozco-Barbosa (2023). TINTO: Converting Tidy Data into Image for Classification with 2-Dimensional Convolutional Neural Networks. SoftwareX 22, 101391. https://doi.org/10.1016/j.softx.2023.101391", "article"),
    "BLE": ("Talla-Chumpitaz et al., 2023", "Talla-Chumpitaz, Castillo-Cara, Orozco-Barbosa and Garcia-Castro (2023). A novel deep learning approach using blurring image techniques for Bluetooth-based indoor localisation. Information Fusion 91, 173-186. https://doi.org/10.1016/j.inffus.2022.10.011", "article"),
    "MIMO": ("Castillo-Cara et al., 2025", "Castillo-Cara, Martinez-Gomez, Ballesteros-Jerez, Garcia-Varea, Garcia-Castro and Orozco-Barbosa (2025). MIMO-Based Indoor Localisation With Hybrid Neural Networks: Leveraging Synthetic Images From Tidy Data for Enhanced Deep Learning. IEEE Journal of Selected Topics in Signal Processing 19(3), 559-571. https://doi.org/10.1109/JSTSP.2025.3555067", "article"),
    "BENCHMARK": ("Liu et al., 2026", "Liu, Castillo-Cara and Garcia-Castro (2026). A comprehensive benchmark of spatial encoding methods for tabular data with deep neural networks. Information Fusion 130, 104088. https://doi.org/10.1016/j.inffus.2025.104088", "article"),
    "PERMGRAD": ("Escalera-Gonzalez et al., 2026", "Escalera-Gonzalez, Castillo-Cara, Rincon-Zamorano and Orozco-Barbosa (2026). PermGrad: Interpretable Hybrid Neural Networks with synthetic images for tabular data. Knowledge-Based Systems 350, 116507. https://doi.org/10.1016/j.knosys.2026.116507", "article"),
    "KAN": ("Mondragon-Ruiz et al., 2026", "Mondragon-Ruiz, Liu, Castillo-Cara and Garcia-Castro (2026). Interpretable CNN-KAN hybrid architectures for tabular data with synthetic image encoding. Information Processing and Management 63, 104954. https://doi.org/10.1016/j.ipm.2026.104954", "article"),
    "CLUSTERS": ("Martinez-Moreno et al., 2026", "Martinez-Moreno, Liu, Castillo-Cara, Suni-Lopez and Garcia-Castro (2026). CLUSTERS: Instance-Centric Synthetic Images for Tabular Learning and Functional Analysis of Hybrid Fusion. Preprint, HAL hal-05755301. https://hal.science/hal-05755301v1", "preprint"),
    "IGTD": ("Zhu et al., 2021", "Zhu et al. (2021). Converting tabular data into images for deep learning with convolutional neural networks. Scientific Reports 11, 11325. https://doi.org/10.1038/s41598-021-90923-y", "article"),
    "REFINED": ("Bazgir et al., 2020", "Bazgir et al. (2020). Representation of features as images with neighborhood dependencies for compatibility with convolutional neural networks. Nature Communications 11, 4391. https://doi.org/10.1038/s41467-020-18197-y", "article"),
    "REFINED_ENS": ("Bazgir et al., 2021", "Bazgir, Ghosh and Pal (2021). Investigation of REFINED CNN ensemble learning for anti-cancer drug sensitivity prediction. Bioinformatics 37 (Supplement 1), i42-i50. https://doi.org/10.1093/bioinformatics/btab336", "article"),
    "DEEPINSIGHT": ("Sharma et al., 2019", "Sharma et al. (2019). DeepInsight: A methodology to transform a non-image data to an image for convolution neural network architecture. Scientific Reports 9, 11399. https://doi.org/10.1038/s41598-019-47765-6", "article"),
    "FOTOMICS": ("Zandavi et al., 2023", "Zandavi, Liu, Chung, Anaissi and Vafaee (2023). Fotomics: Fourier transform-based omics imagification for deep learning-based cell-identity mapping using single-cell omics profiles. Artificial Intelligence Review 56, 7263-7278. https://doi.org/10.1007/s10462-022-10357-4", "article"),
    "TABMAP": ("Yan et al., 2025", "Yan, Islam and Xing (2025). Interpretable discovery of patterns in tabular data via spatially semantic topographic maps. Nature Biomedical Engineering 9, 471-482. https://doi.org/10.1038/s41551-024-01268-6", "article"),
    "LIAN": ("Lian et al., 2026", "Lian, Liu, Tan, Zou, Lin and Zeng (2026). Understanding Gene Expression-to-Image Learning: Spatial Structure and Information Fidelity. Preprint, arXiv:2610.17699. https://arxiv.org/abs/2610.17699", "preprint"),
    "LOZA": ("Loza et al., 2026", "Loza, Grijalva, Milara, Bote-Curiel, Lara-Abelenda and Chushig-Muzo (2026). Test-Time Augmentation for Tabular-to-Image Classifiers under Distribution Shifts. Preprint, arXiv:2608.03557. https://arxiv.org/abs/2608.03557", "preprint"),
    "WANG": ("Wang et al., 2026", "Wang, Elgendi and Shin (2026). Instability and performance limits of convolutional neural networks on non-sequential medical tabular data: an empirical investigation. Scientific Reports 16, 11914. https://doi.org/10.1038/s41598-026-39875-9", "article"),
    "BARS": ("Sharma and Kumar, 2022", "Sharma and Kumar (2022). Classification with 2-D convolutional neural networks for breast cancer diagnosis. Scientific Reports 12, 21857. https://doi.org/10.1038/s41598-022-26378-6", "article"),
    "SUPERTML": ("Sun et al., 2019", "Sun et al. (2019). SuperTML: Two-Dimensional Word Embedding for the Precognition on Structured Tabular Data. IEEE/CVF CVPR Workshops, 2973-2981. https://doi.org/10.1109/CVPRW.2019.00360", "article"),
    "FEATUREWRAP": ("Li et al., 2017", "Li, Qin, Huang, Yang and Ye (2017). Intrusion Detection Using Convolutional Neural Networks for Representation Learning. Neural Information Processing (ICONIP), Springer, 858-866. https://doi.org/10.1007/978-3-319-70139-4_87", "article"),
    "BIE": ("Halladay et al., 2025", "Halladay et al. (2025). BIE: Binary Image Encoding for the Classification of Tabular Data. Journal of Data Science 23(1), 109-129. https://doi.org/10.6339/24-JDS1122", "article"),
}

# BP1: lost or shared -----------------------------------------------------------------------
BP1_TITLE_SHARED = "Several features share a pixel"
BP1_TITLE_LOST = "Some features do not reach the synthetic image"
BP1_LOST = "{n_lost} of {F} features never {reach} the synthetic image: {names}."
BP1_SHARED = "{n_col} of {F} features share their pixel with others."
BP1_CANVAS = "The synthetic image has {cells} and there are {F} features."
BP1_HOW_AVERAGE = "{method} turns the position of each feature into a pixel by rounding. When two positions round to the same pixel, it writes {combination} there."
BP1_HOW_OVERWRITE = "TINTO turns the position of each feature into a pixel by rounding. Without blur it writes the features one after another, so when two of them fall in the same pixel the last one replaces the others."
BP1_HOW_BLUR = "TINTO turns the position of each feature into a pixel by rounding. Where the spots of two features meet, blur combines them ({option})."
BP1_HOW_BARS = "The gaps between the bars use all the height of the synthetic image, so there is no room left to draw a longer or a shorter bar."
BP1_HOW_INTERVAL = "FeatureWrap divides the range that each feature had in `fit` into intervals. A feature that was constant there has only one, so every value gets the same code."
BP1_HOW_OTHER = "With these settings, no value of the feature changes the synthetic image that is drawn."
BP1_COMBINATION = {"avg": "their average", "rev": "their average weighted by relevance"}
BP1_WHY_LOST = "A model that only sees the synthetic images cannot learn from a feature that does not reach them, however useful it is in the tabular data. It is easy to miss: the synthetic images look normal and the training runs."
BP1_WHY_SHARED = "Where there were several values the model receives one. Two rows with different values can give the same pixel there, and nothing in that pixel tells them apart."
BP1_HELPS_RELOCATION = "Relocation gives every feature its own pixel and keeps it close to the place that the method chose. A larger image size alone does not guarantee it, because two similar features can still round to the same pixel."
BP1_HELPS_CANVAS = "With at least one pixel for each feature, there is room for all of them."
BP1_HELPS_OTHER = "After the change, a different value gives a different synthetic image, so the model has something to learn from."
BP1_PUB = {
    "DeepInsight": ("The authors of DeepInsight warn that, when the synthetic image is small for the number of features, many of them overlap and the synthetic image may be less accurate.", ("DEEPINSIGHT",)),
    "Fotomics": ("The authors of Fotomics also note that in a small synthetic image several features can fall in the same pixel.", ("FOTOMICS",)),
    "TINTO": ("In the work where TINTO comes from, the authors already avoid superimposing features, because the information of one of them would be lost.", ("BLE",)),
}
BP1_PUB_RELOCATION = ("A preprint on gene expression, by other authors, gave each gene its own pixel in DeepInsight: the average results improved, while enlarging the image size without relocating changed little.", ("LIAN",))
BP1_LARGER_CANVAS = (
    "Use an image size with at least {F} pixels. TINTOlib then relocates the features, so that each "
    "one has its own pixel."
)
BP1_RELOCATE = "Let TINTOlib relocate the features, so that each one has its own pixel."
BP1_NOT_ADMITTED = (
    "Relocation could not be applied with this configuration. Use the settings that it admits."
)
BP1_NOT_ADMITTED_DATA = (
    "Relocation could not be applied with this data: it needs unique feature names and finite "
    "values after the transformer."
)
BP1_LARGER_SIZE = "Use a larger `image_size`."
BP1_BLUR = (
    "If you need this image size, `blur=True` combines the features instead of overwriting them. "
    "Then check again that every feature changes the synthetic image."
)
BP1_ZERO_HEIGHT = "Leave more space between the bars, so that the synthetic image has height for them."
BP1_SINGLE_INTERVAL = (
    "Remove the feature, or fit the encoder with TRAIN data in which it varies."
)
BP1_SINGLE_INTERVALS = (
    "Remove those features, or fit the encoder with TRAIN data in which they vary."
)
BP1_CHECK = "After the change, the collision rate should be 0 and no feature should be lost."
BP1_CHECK_NO_RATE = "After the change, no feature should be lost."
BP1_LIMITS_RELOCATION = (
    "Relocation gave better results in most of our comparisons on development data, but not in "
    "every dataset or architecture. Compare both options with validation data."
)
BP1_LIMITS_FOTOMICS = " Fotomics was not compared with its default settings."  # added to it
BP1_LIMITS_OTHER = "Whether the lost feature matters for the task is a separate question."

# BP2: what the PNG does with the values ----------------------------------------------------
BP2_PER_IMAGE_TITLE = "The PNG changes the meaning of the {level}s"
BP2_PER_IMAGE = "When it is written as PNG, each synthetic image is scaled to its own minimum and maximum."
BP2_PER_IMAGE_COUPLED = " In the probe, {n_out} of {F} features changed pixels that are not theirs."
BP2_PER_IMAGE_HOW_IT = "To write a PNG, the smallest value of the synthetic image becomes one end of the scale and the largest becomes the other. So one very large feature can change the {level} of all the others, although their values are the same."
BP2_PER_IMAGE_WHY = "The same value can be a different {level} in two synthetic images. The model still sees how the features of one row compare with each other, but not whether a value is high or low compared with other rows."
BP2_PER_IMAGE_TRY = "Option A: use one fixed scale for every synthetic image. Option B: use the exact values, without PNG."
BP2_PER_IMAGE_TRY_B = "Use the exact values, without PNG."
BP2_PER_IMAGE_HELPS = "With one fixed scale, a {level} stands for the same value, up to the 256 levels of the PNG, in TRAIN, in validation and in new data. An array keeps the numbers of the synthetic image without that rounding."
BP2_PER_IMAGE_CHECK = "With option A, no value should be outside the limits."
BP2_PER_IMAGE_LIMITS = "Which one works better depends on your data and your model: compare them with validation data. Changing the export means training again."
BP2_CLIPPED_TITLE = "The PNG clips some values"
BP2_CLIPPED = (
    "{p_low} of the native values are below the limits of the PNG and {p_high} are above."
)
BP2_CLIPPED_HOW_IT = "The limits of the scale were fixed when the encoder was fitted. Some values of these rows are outside them, and the PNG has no {level} left for what is beyond its ends."
BP2_CLIPPED_WHY = "Different values become the same {level}, and it happens to the most extreme ones."
BP2_CLIPPED_TRY = (
    "Check whether those rows are outside the range of TRAIN. If they are expected, use wider "
    "limits or the exact values."
)
BP2_CLIPPED_HELPS = "Wider limits leave room for those values, and an array has no limits. If the rows really are outside the range of TRAIN, look at them first: the model has not seen anything like them."
BP2_CLIPPED_CHECK = "No value should be outside the limits."
BP2_LIMITS = "A model must be used with the same kind of synthetic image it was trained with: changing the export means training again."

# BP3: blur ---------------------------------------------------------------------------------
BP3_TITLE = "Blur is active"
BP3_PROBLEM = "Blur is active ({mode}, {option})."
BP3_HOW = "Each feature is drawn as a spot: strongest in its own pixel and weaker around it. Where two spots meet, TINTO combines them ({option})."
BP3_WHY = "Blur gives the filters of a CNN something to look at around each feature. In exchange, a pixel no longer belongs to one feature, and neighboring pixels tend to be alike because of the blur, whatever the data."
BP3_TRY = "Treat `blur` and its parameters as hyperparameters, and choose them with validation data."
BP3_HELPS = "No radius is best for every dataset: it decides how much of the synthetic image carries information and how much the features mix. That is why it is worth comparing."
BP3_PUB = ("The authors of TINTO propose blur to add context around each feature and report better results with it in indoor localization. PermGrad turns it off, so that each pixel can be traced back to its features.", ("TINTO", "MIMO", "PERMGRAD"))
BP3_CODE_COMMENT = "# train a model with each one and compare them with validation data"
BP3_LIMITS = "A larger support or a higher Moran's I after blurring is not a sign of a better synthetic image."

# BP4: separate groups ----------------------------------------------------------------------
BP4_TITLE = "The features are spread out in separate groups"
BP4_PROBLEM = (
    "Features change {share} of the synthetic image, in {groups} of pixels that do not touch."
)
BP4_CHANNEL = "In channel {channel}, f"
BP4_NO_EDGES = (
    " No two of them are neighbors, so Moran's I and Geary's C cannot be computed on them."
)
BP4_HOW = "The method decides how close the features are, but it does not ask them to touch. On a synthetic image with many more pixels than features, they end up as islands."
BP4_WHY = "The first layers of a CNN look through small windows. If the features are far apart, each window sees few of them, often only one, and only deeper layers can combine them. The statistics of the whole synthetic image are also dominated by the background."
BP4_TRY = "Read the statistics on the pixels that features change (`J`, or `S` if you want those that vary). With a small CNN, check that it can see several features at once; if not, compare a smaller image size or larger filters."
BP4_HELPS = "On those pixels the numbers describe your features and not the empty space. And a network that sees several features at once can use how they are placed."
BP4_LIMITS = "A higher Moran's I does not mean that a model learns better."

# BP5: image sizes --------------------------------------------------------------------------
BP5_TITLE_EMPTY = "Most of the synthetic image is empty"   # as in R1: it has at least twice the pixels needed
BP5_TITLE_FITS = "Other image sizes are possible"         # the rest
BP5_PROBLEM = "The image size is {height}x{width}: {cells} pixels for {n} {items}, which leaves {empty} to spare."
BP5_PROBLEM_FULL = "The image size is {height}x{width}: {cells} pixels for {n} {items}, with none to spare."
BP5_PROBLEM_BLUR = "The image size is {height}x{width}: {cells} pixels for the centers of {n} features. Blur also uses the pixels around them."
BP5_HOW = "The synthetic image does not have to be square: `image_size=(height, width)` accepts a rectangle. By default, {default}."
BP5_DEFAULTS = {
    "fixed": "this method uses 20x20, whatever the number of features",  # TINTO, DeepInsight, Fotomics
    "square": "this method uses the smallest square that holds all the {items}",  # IGTD, REFINED, CLUSTERS
}
BP5_WHY = "Empty pixels say nothing about the row, but they are stored, read and convolved like the rest. A rectangle usually leaves fewer of them. A square fits more networks: many pretrained ones expect it, and in a ViT the patch must divide both sides exactly."
BP5_WHY_FREE = "In this method the empty space also has a use: it lets the features stay near the place that the method chose. With no pixels to spare, relocation may have to move many of them."  # added in TINTO, DeepInsight and Fotomics
BP5_WHY_BLUR = "A larger image size separates the centers of the features, and costs more memory and time. With a smaller one, the blur of more features overlaps. A square fits more networks: many pretrained ones expect it, and in a ViT the patch must divide both sides exactly."  # instead of the two above
BP5_HELPS_BLUR = "You see whether the size makes a difference with your data and your network. After each change, check that every feature still changes the synthetic image."
BP5_TRY = "Compare these sizes with validation data: {options}. If your network needs a larger input, use `zoom`: it repeats each pixel and does not change the layout."
BP5_TRY_NO_ZOOM = "Compare these sizes with validation data: {options}."  # CLUSTERS
BP5_HELPS = "You see whether the empty space costs you anything with your data and your network. After each change, check that no features collide."
BP5_HELPS_ONE_EACH = "You see whether the empty space costs you anything with your data and your network."  # IGTD, REFINED, CLUSTERS
BP5_LIMITS_SHAPE = "The shape alone does not make a better synthetic image, and a rectangle is not better or worse than a square by itself."
BP5_PUB = {
    "TINTO": ("PermGrad compared three square sizes with TINTO without blur. In the smallest one the features collided and in the largest one they were isolated, but the size was not what decided the predictions.", ("PERMGRAD",)),
    "IGTD": ("In our study of CNN-KAN networks, the attribution maps often gave relevance to the empty pixels that complete the grid. With fewer of them, a map is easier to read.", ("KAN",)),
    "REFINED": ("In our study of CNN-KAN networks, the attribution maps often gave relevance to the empty pixels that complete the grid. With fewer of them, a map is easier to read.", ("KAN",)),
    "DeepInsight": ("The authors of IGTD point out that a large part of a DeepInsight synthetic image can be blank.", ("IGTD",)),
}
BP5_CODE_COMMENT = "# compare them with validation data"

# BP6: order and seed -----------------------------------------------------------------------
BP6_TITLE = "The layout can change between fits"
BP6_PROBLEM = "The layout of {method} can depend on {cause}."
BP6_CAUSES = {
    "TINTO": "how ties and collisions between features are resolved",
    "DeepInsight": "how ties and collisions between features are resolved",
    "IGTD": "the column order in which the search starts, and on the random seed",
    "REFINED": "the column order in which the search starts, and on the random seed",
    "Fotomics": "the column order, because it applies a Fourier transform along the features",
}
BP6_CAUSE_TSNE = "the column order and the random seed, because t-SNE places the features"
BP6_CAUSE_SEED = "the random seed"
BP6_CAUSE_CORRELATED = "how ties between the correlations learned in `fit` are resolved"
BP6_CAUSE_FOREST = "the random forest that ranks the features, which uses the random seed"
BP6_CAUSE_ORDER = "the column order"
BP6_HOW = {
    "TINTO": "When several solutions are equally good, or when two features fall in the same pixel without blur, the result depends on which column comes first.",
    "DeepInsight": "When several solutions are equally good, the one that is found first wins, and that can depend on the order of the columns.",
    "IGTD": "IGTD starts with the features in the order of the columns and exchanges them while that lowers its error. Another start can end in another layout.",
    "REFINED": "REFINED starts from a random configuration and improves it with local exchanges. Both steps depend on the seed and on the order of the columns.",
    "Fotomics": "Fotomics applies a Fourier transform along the row, as if the features were a signal, and each frequency gives one position. Moving a column changes which feature goes with each position.",
    "Clusters": "The clustering starts from random prototypes. Another seed can end in other clusters, or in the same ones in other pixels.",
    "t-SNE": "t-SNE starts at random and looks for a good solution near its start. Another seed can place the features in another way.",
    "order": "This method does not learn where to put the features: the order of the columns is the layout.",
    "correlated": "It starts with the feature most correlated with the target in `fit`, and then takes each time the one most correlated with the last. When two are equal, the order of the columns decides.",
    "forest": "The size of each feature comes from a random forest fitted in `fit`, which uses the random seed.",
}
BP6_WHY = "Two fits on the same data can give different synthetic images. A model trained with one layout does not understand the other, and a result obtained with a single layout may owe something to chance."
BP6_TRY = (
    "Fix the column order and the seed, save the fitted encoder, and measure the effect with "
    "`order_audit` and `seed_audit`."
)
BP6_TRY_NO_SEED = (
    "Fix the column order, save the fitted encoder, and measure the effect with `order_audit`."
)
# The audits cannot fit a layout that is learned from the target.
BP6_TRY_TARGET = "Fix the column order and the seed, and save the fitted encoder."
BP6_TRY_CORRELATED = "Fix the column order, and save the fitted encoder."  # BIE has no random_seed
BP6_HELPS = "A saved encoder always places the features in the same way. The audits fit it again with the columns in another order, or with another seed, and count how many synthetic images change: you know then whether this matters in your case."
# CLUSTERS, except kde: its pixels are clusters or latent factors, not features.
BP6_HELPS_CLUSTERS = "A saved encoder always puts the same {thing} in the same pixel. The audits fit it again with the columns in another order, or with another seed, and count how many synthetic images change: you know then whether this matters in your case."
BP6_HOW_FACTORS = "The factors are fitted with a method that uses random numbers. Another seed can give other values."  # when every pixel is a factor
BP6_HELPS_SAVE = "A saved encoder always places the features in the same way."
BP6_PUB = {
    "order": ("A study with one-dimensional CNNs on medical tabular data, without synthetic images, found that their results change with the order of the columns.", ("WANG",)),
    "t-SNE": ("In indoor localization, the authors of TINTO chose PCA because it was more stable than t-SNE.", ("MIMO",)),
    "Fotomics": ("The authors of Fotomics say that the transform assumes an order of the features, which must be the same for every sample.", ("FOTOMICS",)),
    "REFINED": ("The authors of REFINED later combined several maps of the same data, and obtained better results than with a single one.", ("REFINED_ENS",)),
}
BP6_LIMITS = "Another order or seed is not better or worse by itself."

# BP7: batch --------------------------------------------------------------------------------
BP7_TITLE = "Synthetic images depend on the rows transformed together"
BP7_PROBLEM = "The synthetic image of a row changes with the rows transformed with it."
BP7_CONFIGURATION_ONLY = (
    " This follows from the configuration, even if the check saw no difference."
)
BP7_HOW = "Some step uses all the rows that arrive together, for example their maximum, and not only what was learned in `fit`."
BP7_WHY = "The same record gives one synthetic image in validation and another one in use, where it may arrive alone. The results you measured would not be the ones you get."
BP7_TRY_TINTO = "Do not pass `train_m`: it is deprecated, and with `True` each synthetic image depends on the other rows."
BP7_TRY_OTHER = "Do not transform validation or new data with this configuration. If the transformer is yours, make it use only what it learned in `fit`."
BP7_HELPS = "Each synthetic image then depends only on its own row and on what was learned from TRAIN."
BP7_CHECK = "The check must find the same synthetic image alone and inside a batch."  # BP7_HOW in R1
BP7_LIMITS = "The check uses a few rows; not seeing a difference is not a proof."

# BP8: cells of CLUSTERS --------------------------------------------------------------------
BP8_TITLE_CLUSTER = "Each pixel is a cluster, not a feature"
BP8_TITLE_FACTOR = "Each pixel is a latent factor, not a feature"
BP8_TITLE_MIXED = "Each pixel is a cluster or a factor, not a feature"
BP8_PROBLEM = "Each cell is {entity}, not a feature."
BP8_ENTITIES = {
    "kmeans": "the response to a cluster prototype (a centroid)",
    "kmedoids": "the response to a cluster prototype (a medoid)",
    "gaussianMix": "the response to a cluster (a Gaussian mixture component)",
    "aggloKNN": "the response to a cluster (an agglomerative one, predicted by k-NN)",
    "factor": "a latent factor",
    "mixMethod": "a cluster or factor of the algorithm of its channel",
}
BP8_SIZES = (
    " The clusters have between {low} and {high} of the {N} TRAIN samples (median {median})."
)
BP8_SMALL = " {k} of them {has} one sample or none."
# aggloKNN: n_samples is the class that the k-NN predicts, so a cluster can get none
BP8_SIZES_KNN = " The k-NN assigns between {low} and {high} of the {N} TRAIN samples to each cluster (median {median})."
BP8_KNN_NONE = " {k} of them {get} none: they have samples, but other clusters have more neighbors around them. Their pixels still hold the share of neighbors that belongs to them."
BP8_HELPS_KNN = "You see which clusters win the vote of the neighbors and which ones only appear as a share."
BP8_MIX_KNN = " In channel {channel}, the k-NN of aggloKNN decides, so a cluster with samples can get none."
BP8_HOW = "CLUSTERS first groups the TRAIN rows, without looking at the target. Then it describes each row by {relation}, and writes one number in each pixel."
BP8_RELATIONS = {
    "kmeans": "its distance to the center of each group",
    "kmeans_rbf": "how close it is to the center of each group",  # RBFMethod=True
    "kmedoids": "its distance to a representative row of each group",
    "gaussianMix": "the probability that it belongs to each group",
    "aggloKNN": "the share of its neighbors that belong to each group",
    "factor": "its coordinates on a few latent factors",
    "mixMethod": "its relation with the groups or factors of each algorithm, one in each channel",
}
BP8_HOW_FACTOR = "CLUSTERS learns a few latent factors from the TRAIN rows, without looking at the target. Then it describes each row by {relation}, and writes one number in each pixel."
BP8_WHY = "A pixel does not tell you which feature is high or low: it places the row with respect to one group, using all the features at once."
BP8_WHY_FACTOR = "A pixel does not tell you which feature is high or low: it is one factor, computed from all the features at once."
BP8_WHY_SMALL = " A cluster with one sample describes that sample, not a group."
BP8_TRY_CLUSTER = "Read each pixel through its cluster."
BP8_TRY_FACTOR = "Read each pixel through its factor."
BP8_TRY_SMALL = " Try fewer clusters and compare them with validation data."
BP8_HELPS = "Knowing how many samples each cluster has tells you what is behind each pixel. The larger ones describe a pattern; one with very few samples describes little more than those cases."
BP8_HELPS_FACTOR = "With the number of the factor you can go back to the fitted model and see which features weigh most in it."
BP8_PUB = ("In our preprint, the variants that worked best with the synthetic image alone were not the ones that gained most when the tabular data were added. Evaluate the two uses separately.", ("CLUSTERS",))
BP8_CHECK = "After the change, see whether small clusters remain."
BP8_LIMITS = "With `algorithm='kde'` each cell is a feature."

# BP9: attributions -------------------------------------------------------------------------
BP9_TITLE = "A pixel is not always one feature"
BP9_MOST = "Up to {m} features change the same pixel."
BP9_LARGEST = "A feature changes up to {s} pixels."
BP9_HOW = "An attribution map, such as Grad-CAM, gives one number for each position of the synthetic image. Here pixels and features do not match one to one, because {cause}."
BP9_CAUSES = {
    "blur": "blur spreads each feature over its neighbors",
    "shared": "several features share a pixel",
    "region": "each feature is drawn over several pixels",
    "row_scale": "the scale of each row depends on all its features",
    "pair": "each pixel compares two features",
    "bits": "a pixel can hold parts of several features",
    "cluster": "each pixel depends on all the features",
    "scale": "each synthetic image has its own scale",
}
BP9_WHY = "The most important pixel is then not the most important feature. Reading the map directly can give credit to a feature that only shares the place."
BP9_TRY = "To read an attribution map, see first which features each pixel holds."
BP9_HELPS = "`pixel_map()` says which features are behind each pixel, so you know whether a score belongs to one feature or to several. It does not say how much of the score belongs to each one."
BP9_PUB = ("To project Grad-CAM back to the features, PermGrad uses TINTO without blur.", ("PERMGRAD",))  # only TINTO
BP9_LIMITS = (
    "The footprints come from a probe; see `footprint_quality`. An attribution is not evidence "
    "of a causal effect."
)

# BP10: always ------------------------------------------------------------------------------
BP10_TITLE = "Keep TRAIN, validation and TEST apart"
BP10_PROBLEM = "The positions, the scale and the groups are learned in `fit`, from the rows that you give it."
BP10_WHY = "If validation or TEST rows take part in `fit`, the positions and the scale already know something about them, and the result looks better than it is. And a change that helps in one dataset may not help in another."
BP10_TRY = (
    "Fit the encoder only on TRAIN, keep the fitted encoder and the same export with the model, "
    "and choose any change with validation data, never with TEST."
)
BP10_HELPS = "TEST then measures what you want to know: how the model behaves with rows that nothing has seen."
BP10_PUB = ("In our benchmark of 24 datasets, the choice of the method mattered more than the architecture, no architecture was the best overall, and joining the synthetic image with the tabular data (CNN+MLP or ViT+MLP) gave steadier results. Compare more than one combination.", ("BENCHMARK",))
BP10_CODE = """encoder.fit(train)
encoder.transform(train, "images/train")
encoder.transform(validation, "images/validation")
encoder.saveHyperparameters("encoder.pkl")"""
BP10_WITH_EXPERIMENTS = ("TINTO", "IGTD", "REFINED", "DeepInsight", "Fotomics", "Clusters")
BP10_LIMITS = "This report describes the synthetic images; it does not predict performance."
BP10_LIMITS_CODE_ONLY = "This report describes the synthetic images; it does not predict performance. The notes for this method follow from its code, not from experiments."

# BP11: geometric augmentation --------------------------------------------------------------
BP11_TITLE = "Flips and rotations move the features"
BP11_PROBLEM = "In these synthetic images the position says which feature, or which group, a pixel is."
BP11_HOW = "Many training recipes for photographs flip, rotate or crop them at random. In a photograph, a cat is still a cat after a flip. Here, the flip puts the value of one feature in the place of another."
BP11_WHY = "The model can receive the same row in several contradictory versions. In a crop, some features disappear."
# CLUSTERS, except kde
BP11_TITLE_CLUSTERS = "Flips and rotations move the {things}"
BP11_PROBLEM_CLUSTERS = "In these synthetic images the position says which {thing} a pixel is."
BP11_HOW_CLUSTERS = "Many training recipes for photographs flip, rotate or crop them at random. In a photograph, a cat is still a cat after a flip. Here, the flip puts the value of one {thing} in the place of another."
BP11_WHY_CLUSTERS = "The model can receive the same row in several contradictory versions. In a crop, some {things} disappear."
BP11_TRY = "Start without geometric augmentation, and check the default recipe of your training code. If you want to try it, compare it with validation data."
BP11_HELPS = "Without it, each pixel keeps its meaning in every synthetic image of the training."
BP11_CODE = """# only an example: torchvision is not installed with TINTOlib
from torchvision import transforms

# without RandomHorizontalFlip, RandomVerticalFlip, RandomRotation or RandomResizedCrop
transform = transforms.ToTensor()"""
BP11_PUB = ("The published evidence is mixed. In a preprint on gene expression, geometric augmentation lowered the results of DeepInsight with t-SNE and of REFINED, and small changes of intensity were the most consistent choice. Another preprint, on augmentation at prediction time, recommends moderate geometric or intensity changes, although TINTO was the weakest method with the geometric ones in one of its two datasets.", ("LIAN", "LOZA"))
BP11_LIMITS = "It depends on the method, the data and the model."

# BP12: color map of the PNG ----------------------------------------------------------------
BP12_TITLE = "The PNG shows one number as a color"
BP12_PROBLEM = "The PNG uses the `{lut}` color map: each pixel has three channels (R, G and B), but they all come from one number."
BP12_HOW = "A color map is a rule that gives a color to each value. It is made so that people can see the differences."
BP12_WHY = "The three channels are not three measurements, and some of them can go down while the value goes up. The network has to learn that rule before it can use the feature."
BP12_TRY = "Compare it with a gray scale, or use the exact values (`format=\"npy\"`)."  # code: cmap="gray"
BP12_HELPS = "In a gray scale, the {level_gray} always follows the order of the values, and one channel is enough."
BP12_LIMITS = "Color is not an obstacle by itself: compare both with validation data."
BP12_PUB = ("REFINED uses `viridis` by default in TINTOlib. In our benchmark, with the standard settings of each method, it had the best average rank, without a significant difference from most of the others.", ("BENCHMARK",))  # only REFINED

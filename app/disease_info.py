DISEASE_INFO = {

    "Tomato___healthy": {
        "title": "Healthy Tomato Plant",
        "status": "Healthy",
        "description": "The tomato leaf shows no obvious symptoms of early or late blight.",
        "symptoms": [
            "Green leaves with normal structure",
            "No obvious dark circular lesions",
            "No visible water-soaked patches"
        ],
        "causes": [
            "No specific disease detected by the model."
        ],
        "prevention": [
            "Provide adequate sunlight and water.",
            "Maintain proper spacing between plants.",
            "Inspect leaves regularly for unusual changes.",
            "Use healthy seeds and seedlings."
        ],
        "management": [
            "Continue regular plant monitoring.",
            "Maintain balanced watering and nutrition."
        ]
    },

    "Tomato___Early_blight": {
        "title": "Tomato Early Blight",
        "status": "Disease detected",
        "description": "Early blight is commonly associated with the fungal pathogen Alternaria solani.",
        "symptoms": [
            "Dark brown spots on older leaves",
            "Concentric rings inside larger spots",
            "Yellowing around infected areas",
            "Leaves may dry and fall."
        ],
        "causes": [
            "Fungal infection by Alternaria species.",
            "Infected plant debris can carry the pathogen.",
            "Wet foliage and favorable environmental conditions encourage disease."
        ],
        "prevention": [
            "Avoid overhead watering.",
            "Maintain good airflow between plants.",
            "Use mulch to reduce soil splashing.",
            "Rotate crops and remove infected plant debris."
        ],
        "management": [
            "Remove severely affected leaves carefully.",
            "Clean tools after handling infected plants.",
            "Monitor the plant for disease progression.",
            "Seek local agricultural guidance if the disease spreads."
        ]
    },

    "Tomato___Late_blight": {
        "title": "Tomato Late Blight",
        "status": "Disease detected",
        "description": "Late blight is caused by Phytophthora infestans, a destructive plant pathogen.",
        "symptoms": [
            "Water-soaked patches on leaves",
            "Irregular dark brown or purple-brown lesions",
            "White growth may appear on the underside of leaves in humid conditions",
            "Infection may spread to stems and fruits."
        ],
        "causes": [
            "Infection by Phytophthora infestans.",
            "Cool and wet conditions favor disease development.",
            "Spores can spread through wind and rain."
        ],
        "prevention": [
            "Keep foliage as dry as possible.",
            "Provide adequate spacing and airflow.",
            "Inspect plants regularly.",
            "Remove volunteer tomato and potato plants."
        ],
        "management": [
            "Isolate and promptly remove confirmed infected plant material.",
            "Do not compost suspected late-blight material.",
            "Seek local agricultural advice promptly because the disease can spread rapidly.",
            "Use only locally approved treatments according to their label."
        ]
    },

    "Potato___healthy": {
        "title": "Healthy Potato Plant",
        "status": "Healthy",
        "description": "The potato leaf shows no obvious symptoms of early or late blight.",
        "symptoms": [
            "Green leaves with normal structure",
            "No obvious dark circular lesions",
            "No visible water-soaked patches"
        ],
        "causes": [
            "No specific disease detected by the model."
        ],
        "prevention": [
            "Use certified healthy seed potatoes.",
            "Maintain proper plant spacing.",
            "Avoid excessive moisture on leaves.",
            "Inspect plants regularly."
        ],
        "management": [
            "Continue regular monitoring.",
            "Maintain balanced watering and nutrition."
        ]
    },

    "Potato___Early_blight": {
        "title": "Potato Early Blight",
        "status": "Disease detected",
        "description": "Potato early blight is commonly caused by Alternaria solani.",
        "symptoms": [
            "Dark brown spots on older leaves",
            "Concentric ring patterns inside lesions",
            "Yellowing around affected areas",
            "Premature drying and dropping of leaves."
        ],
        "causes": [
            "Fungal infection by Alternaria solani.",
            "Infected crop debris can carry the pathogen.",
            "Favorable moisture and weather conditions encourage infection."
        ],
        "prevention": [
            "Practice crop rotation.",
            "Remove infected plant debris.",
            "Avoid prolonged leaf wetness.",
            "Maintain good airflow."
        ],
        "management": [
            "Remove affected leaves where practical.",
            "Avoid excessive overhead irrigation.",
            "Monitor nearby plants for symptoms.",
            "Seek local agricultural guidance if symptoms spread."
        ]
    },

    "Potato___Late_blight": {
        "title": "Potato Late Blight",
        "status": "Disease detected",
        "description": "Potato late blight is caused by Phytophthora infestans.",
        "symptoms": [
            "Water-soaked leaf spots",
            "Dark brown or purple-black lesions",
            "White growth may appear under leaves in humid conditions",
            "Stems and tubers may also become infected."
        ],
        "causes": [
            "Infection by Phytophthora infestans.",
            "Cool and wet weather favors disease development.",
            "Infected potato tubers and plant material can spread infection."
        ],
        "prevention": [
            "Use certified disease-free seed potatoes.",
            "Maintain good airflow.",
            "Avoid prolonged leaf wetness.",
            "Remove volunteer potato plants and infected crop debris."
        ],
        "management": [
            "Remove and properly dispose of confirmed infected plant material.",
            "Do not use infected tubers as seed.",
            "Monitor nearby plants carefully.",
            "Seek local agricultural guidance promptly."
        ]
    }
}


def get_disease_info(class_name):
    return DISEASE_INFO.get(class_name)
class CollisionComponent:
    """Represents a processed collision component."""
    def __init__(self, parent, obj_path, rel_obj_path):
        self._parent = parent               # SelectionSetComponent
        self.obj_path = obj_path
        self.rel_obj_path = rel_obj_path
        self.mass_properties = None         # MassProperties object
        self.cylinder_components = []       # List[CylinderComponent]
        self.non_cylinder_bodies = []       # List[BRepBody]
        self.decomposition_bodies = []      # List[BRepBody]

    @property
    def clean_name(self):
        return self._parent.clean_name

    @property
    def class_id(self):
        return self._parent.class_id

    @property
    def class_center(self):
        return self._parent.class_center

    def is_cylinder_only(self):
        return len(self.cylinder_components) > 0 and len(self.non_cylinder_bodies) == 0
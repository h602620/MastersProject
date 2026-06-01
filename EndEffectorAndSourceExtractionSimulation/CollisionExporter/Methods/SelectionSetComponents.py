from Methods.Visuals import VisualComponent
from Methods.Collisions import CollisionComponent

class SelectionSetComponent:
    """Represents a parsed selection set with all its resolved data."""
    def __init__(self, name, clean_name, class_name, component_name, class_id,
                 class_center, is_visual, is_class_visual):
        self.name = name
        self.clean_name = clean_name
        self.class_name = class_name
        self.component_name = component_name
        self.class_id = class_id
        self.class_center = class_center
        self.is_visual = is_visual
        self.is_class_visual = is_class_visual
        self.mass_properties = None         # MassProperties object
        self.visual: VisualComponent | None = None
        self.collision: CollisionComponent | None = None

    @property
    def folder_name(self):
        if self.component_name:
            return f"{self.class_name}_{self.component_name.replace(' ', '_')}"
        return self.class_name

    def has_visual(self):
        return self.visual is not None

    def has_collision(self):
        return self.collision is not None

    def has_mass_properties(self):
        return self.mass_properties is not None

    def set_visual(self, folder_name, obj_path, rel_obj_path):
        """Create and attach a VisualComponent to this selection set."""
        self.visual = VisualComponent(folder_name, obj_path, rel_obj_path)

    def set_collision(self, obj_path, rel_obj_path):
        """Create and attach a CollisionComponent to this selection set."""
        self.collision = CollisionComponent(self, obj_path, rel_obj_path)